// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! The bootstrap server: the HTTP rendezvous of a disaggregated deployment's
//! data-source ranks (a Prefill node's for PD, an encode node's for EPD) and
//! the ranks that read from them.
//!
//! * `PUT /route`: a source rank registers its control address under its
//!   attention DP group and TP rank, with its node's parallel sizes.
//! * `GET /route?engine_rank=-1&target_dp_group=-1`: the node's parallel
//!   sizes (and, for a cache-transfer node, its logical cache layout and
//!   per-stage field placement).
//! * `GET /route?engine_rank=R&target_dp_group=G`: one rank's address.
//! * `GET /health`: liveness.
//!
//! The routes and payloads are those of the Python server this replaced.
//! Plain HTTP/1.1, one request per connection.

use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Read, Write},
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};

#[cfg(unix)]
use std::{os::fd::AsRawFd, time::Instant};

use serde_json::{json, Value};

use crate::layout::{contract::Contract, route::validate_stage_fields};

/// The largest request the server reads.
const MAX_REQUEST_BYTES: usize = 4 << 20;

/// How long one connection may take to send its request.
const READ_TIMEOUT: Duration = Duration::from_secs(10);

/// How long an idle HTTP/1.1 keep-alive connection stays open between requests.
const KEEPALIVE_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum sequential requests served on a single keep-alive TCP connection.
const MAX_KEEPALIVE_REQUESTS: usize = 1024;

/// How often the accept loop and idle keep-alive connections check for shutdown.
const ACCEPT_POLL: Duration = Duration::from_millis(50);

#[cfg(unix)]
#[allow(unsafe_code)]
fn wait_for_connection(listener: &TcpListener) -> std::io::Result<()> {
    let mut pollfd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let deadline = Instant::now() + ACCEPT_POLL;
    loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Ok(());
        };
        let timeout = i32::try_from(remaining.as_millis()).unwrap_or(i32::MAX);
        pollfd.revents = 0;
        // SAFETY: `pollfd` points to one initialized descriptor owned by the
        // listener, and the call does not outlive either local value.
        let result = unsafe { libc::poll(&mut pollfd, 1, timeout) };
        if result == 0 {
            return Ok(());
        }
        if result > 0 {
            if (pollfd.revents & libc::POLLNVAL) != 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "bootstrap listener descriptor is invalid",
                ));
            }
            if (pollfd.revents & (libc::POLLERR | libc::POLLHUP)) != 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Other,
                    format!("bootstrap listener poll error (revents={:#x})", pollfd.revents),
                ));
            }
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[cfg(not(unix))]
fn wait_for_connection(_: &TcpListener) -> std::io::Result<()> {
    thread::sleep(ACCEPT_POLL);
    Ok(())
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn wait_for_stream_readable(
    stream: &TcpStream,
    stop: &AtomicBool,
    idle_timeout: Duration,
) -> bool {
    let deadline = Instant::now() + idle_timeout;
    let mut pollfd = libc::pollfd {
        fd: stream.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    while !stop.load(Ordering::Relaxed) {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return false;
        };
        let slice = remaining.min(ACCEPT_POLL);
        let timeout = i32::try_from(slice.as_millis()).unwrap_or(i32::MAX);
        pollfd.revents = 0;
        // SAFETY: `pollfd` points to one initialized descriptor owned by `stream`.
        let result = unsafe { libc::poll(&mut pollfd, 1, timeout) };
        if result > 0 {
            return (pollfd.revents & libc::POLLNVAL) == 0;
        }
        if result < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() != std::io::ErrorKind::Interrupted {
                return false;
            }
        }
    }
    false
}

#[cfg(not(unix))]
fn wait_for_stream_readable(_: &TcpStream, stop: &AtomicBool, _: Duration) -> bool {
    !stop.load(Ordering::Relaxed)
}

/// What a source node registers besides its ranks' addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Registry {
    /// Addresses and parallel sizes only (an EPD encode node).
    Addresses,
    /// Also the node's logical cache layout and per-stage field placement,
    /// identical on every rank (a PD Prefill node).
    CacheLayouts,
}

/// One registered source rank.
#[derive(Debug, Clone)]
struct RankAddress {
    ip: Value,
    port: i64,
    readiness: Option<(String, String)>,
}

/// What the source ranks registered.
#[derive(Debug, Default)]
struct Table {
    instance_id: String,
    revision: u64,
    world_size: Option<Value>,
    dp_size: Option<Value>,
    tp_size_per_dp_rank: Option<i64>,
    pp_size: Option<i64>,
    /// The Prefill node's decode allocation policy, as its ranks registered
    /// it; a node that registers none allocates early.
    decode_allocation_policy: Option<Value>,
    /// DP group -> TP rank within it -> address.
    ranks: HashMap<i64, HashMap<i64, RankAddress>>,
    /// The first registered layout's wire form, and the layout.
    cache_layout: Option<(String, Contract)>,
    cache_fields_by_stage: Option<Vec<Vec<String>>>,
}

/// A request the server refuses, with its status and text.
struct Refusal(u16, String);

fn internal(message: impl Into<String>) -> Refusal {
    Refusal(500, message.into())
}

/// Python's `int(value)` of a JSON integer or numeric string.
fn integer(value: Option<&Value>, name: &str) -> Result<i64, Refusal> {
    let value = value.ok_or_else(|| internal(format!("missing {name}")))?;
    value
        .as_i64()
        .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
        .ok_or_else(|| internal(format!("{name} is not an integer")))
}

impl Table {
    /// Record a cache-transfer node's layout and stage placement
    /// (`MooncakeKVBootstrapServer._ingest_put_extra`): every rank registers
    /// the same.
    fn ingest_cache_layout(&mut self, data: &Value) -> Result<(), Refusal> {
        let wire = data
            .get("cache_layout")
            .and_then(Value::as_str)
            .filter(|wire| wire.is_ascii())
            .ok_or_else(|| internal("CachePD bootstrap layout must be a string"))?;
        let layout = Contract::from_wire(wire.as_bytes())
            .map_err(|_| internal("CachePD bootstrap layout is invalid"))?;
        let stages = data
            .get("cache_fields_by_stage")
            .and_then(Value::as_array)
            .ok_or_else(|| internal("CachePD requires explicit stage field placement"))?
            .iter()
            .map(|stage| {
                stage
                    .as_array()
                    .ok_or_else(|| internal("CachePD requires explicit stage field placement"))?
                    .iter()
                    .map(|field| {
                        field.as_str().map(str::to_owned).ok_or_else(|| {
                            internal(
                                "cache stage placement must cover every logical field exactly once",
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        validate_stage_fields(&layout, &stages).map_err(|error| internal(error.0))?;
        if stages.len() as i64 != integer(data.get("pp_size"), "pp_size")? {
            return Err(internal(
                "CachePD placement does not match pipeline stage count",
            ));
        }
        if self
            .cache_fields_by_stage
            .as_ref()
            .is_some_and(|known| *known != stages)
        {
            return Err(internal(
                "CachePD prefill ranks registered incompatible field placement",
            ));
        }
        if self
            .cache_layout
            .as_ref()
            .is_some_and(|(_, known)| *known != layout)
        {
            return Err(internal(
                "CachePD prefill ranks registered incompatible layouts",
            ));
        }
        if self.cache_layout.is_none() {
            self.cache_layout = Some((wire.to_owned(), layout));
        }
        self.cache_fields_by_stage = Some(stages);
        Ok(())
    }

    /// `PUT /route`: a source rank registers.
    fn register(&mut self, registry: Registry, body: &[u8]) -> Result<(), Refusal> {
        let data: Value =
            serde_json::from_slice(body).map_err(|_| internal("the registration is not JSON"))?;
        let field = |key: &str| {
            data.get(key)
                .cloned()
                .ok_or_else(|| internal(format!("missing {key}")))
        };
        let role = field("role")?;
        let world_size = field("world_size")?;
        let dp_size = field("dp_size")?;
        let ip = field("rank_ip")?;
        let port = integer(data.get("rank_port"), "rank_port")?;
        let engine_rank = integer(data.get("engine_rank"), "engine_rank")?;
        if registry == Registry::CacheLayouts {
            self.ingest_cache_layout(&data)?;
        }
        self.world_size.get_or_insert_with(|| world_size.clone());
        self.dp_size.get_or_insert_with(|| dp_size.clone());
        if let Some(pp_size) = data.get("pp_size") {
            self.pp_size = Some(integer(Some(pp_size), "pp_size")?);
        }
        // What the Decode ranks must do before they allocate; absent, early.
        if let Some(policy) = data.get("decode_allocation_policy") {
            self.decode_allocation_policy = Some(policy.clone());
        }
        // With PP the per-DP world spans the stages; the table keys by the
        // dense stage-major rank.
        let world = integer(Some(&world_size), "world_size")?;
        let dp = integer(Some(&dp_size), "dp_size")?;
        if dp == 0 {
            return Err(internal("dp_size must not be zero"));
        }
        let tp_size_per_dp_rank = world.div_euclid(dp);
        self.tp_size_per_dp_rank.get_or_insert(tp_size_per_dp_rank);
        if role.as_str() == Some("Prefill") {
            if tp_size_per_dp_rank == 0 {
                return Err(internal("world_size must not be below dp_size"));
            }
            let dp_group = engine_rank.div_euclid(tp_size_per_dp_rank);
            let tp_rank = engine_rank.rem_euclid(tp_size_per_dp_rank);
            self.ranks.entry(dp_group).or_default().insert(
                tp_rank,
                RankAddress {
                    readiness: data
                        .get("epd_readiness")
                        .map(|v| serde_json::from_value(v.clone()))
                        .transpose()
                        .map_err(|_| internal("invalid EPD readiness endpoint"))?,
                    ip,
                    port,
                },
            );
            self.revision += 1;
            tracing::debug!(engine_rank, port, "a source rank registered");
        }
        Ok(())
    }

    fn route_version(&self) -> String {
        format!("{}:{}", self.instance_id, self.revision)
    }

    fn epd_route(&self) -> Result<Value, Refusal> {
        let Some(size) = self.tp_size_per_dp_rank else {
            return Err(Refusal(503, "starting".into()));
        };
        let groups = integer(self.dp_size.as_ref(), "dp_size")?;
        let groups = (0..groups)
            .map(|dp| {
                (0..size)
                    .map(|rank| {
                        let address = self
                            .ranks
                            .get(&dp)
                            .and_then(|group| group.get(&rank))
                            .ok_or_else(|| Refusal(503, "incomplete PD route".into()))?;
                        address.readiness.as_ref().ok_or_else(|| {
                            Refusal(409, "P rank does not support EPD admission".into())
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(json!([
            format!("{}:{}", self.instance_id, self.revision),
            groups
        ]))
    }

    /// `GET /route`: the node's parallel sizes, or one rank's address.
    fn route(&self, registry: Registry, query: &HashMap<String, String>) -> Result<Value, Refusal> {
        if let Some(expected) = query.get("route_version") {
            if *expected != format!("{}:{}", self.instance_id, self.revision) {
                return Err(Refusal(
                    409,
                    "the requested P route has been replaced".into(),
                ));
            }
        }
        let (Some(engine_rank), Some(dp_group)) = (
            query.get("engine_rank").filter(|value| !value.is_empty()),
            query
                .get("target_dp_group")
                .filter(|value| !value.is_empty()),
        ) else {
            return Err(Refusal(
                400,
                "Missing inputs for bootstrap server.".to_owned(),
            ));
        };
        let parse = |value: &str, name: &str| {
            value
                .trim()
                .parse::<i64>()
                .map_err(|_| internal(format!("{name} is not an integer")))
        };
        let engine_rank = parse(engine_rank, "engine_rank")?;
        let dp_group = parse(dp_group, "target_dp_group")?;
        if engine_rank == -1 && dp_group == -1 {
            let mut info = json!({
                "route_version": format!("{}:{}", self.instance_id, self.revision),
                "prefill_tp_size": self.world_size.clone().unwrap_or(Value::Null),
                "prefill_dp_size": self.dp_size.clone().unwrap_or(Value::Null),
                "prefill_pp_size": self.pp_size.unwrap_or(1),
            });
            if let Some(policy) = &self.decode_allocation_policy {
                info["prefill_decode_allocation_policy"] = policy.clone();
            }
            if registry == Registry::CacheLayouts {
                info["cache_layout"] = self
                    .cache_layout
                    .as_ref()
                    .map_or(Value::Null, |(wire, _)| Value::from(wire.as_str()));
                info["cache_fields_by_stage"] = self
                    .cache_fields_by_stage
                    .as_ref()
                    .map_or(Value::Null, |stages| json!(stages));
            }
            return Ok(info);
        }
        let address = self
            .ranks
            .get(&dp_group)
            .and_then(|ranks| ranks.get(&engine_rank))
            .ok_or_else(|| internal("Bootstrap info not Found"))?;
        Ok(json!({"rank_ip": address.ip, "rank_port": address.port}))
    }
}

/// One parsed request.
pub(crate) struct Request {
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) query: HashMap<String, String>,
    pub(crate) if_none_match: Option<String>,
    body: Vec<u8>,
}

/// `%XX` and `+` decoding of a query component.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let escaped = (bytes[index] == b'%')
            .then(|| bytes.get(index + 1..index + 3))
            .flatten()
            .and_then(|hex| std::str::from_utf8(hex).ok())
            .and_then(|hex| u8::from_str_radix(hex, 16).ok());
        match (escaped, bytes[index]) {
            (Some(byte), _) => {
                out.push(byte);
                index += 3;
                continue;
            }
            (None, b'+') => out.push(b' '),
            (None, byte) => out.push(byte),
        }
        index += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

enum ReadOutcome {
    Request(Request, bool),
    Eof,
    BadRequest,
}

fn read_http_request(stream: &TcpStream) -> ReadOutcome {
    let mut reader = BufReader::new(stream.take(MAX_REQUEST_BYTES as u64));
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) => return ReadOutcome::Eof,
        Ok(_) => {}
        Err(_) => return ReadOutcome::BadRequest,
    }
    let mut parts = line.split_whitespace();
    let Some(method) = parts.next().map(str::to_owned) else {
        return ReadOutcome::BadRequest;
    };
    let Some(target) = parts.next().map(str::to_owned) else {
        return ReadOutcome::BadRequest;
    };
    let version = parts.next().unwrap_or("HTTP/1.1");
    let mut keep_alive = !version.eq_ignore_ascii_case("HTTP/1.0");
    let mut if_none_match: Option<String> = None;
    let mut length = 0usize;
    loop {
        let mut header = String::new();
        match reader.read_line(&mut header) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => return ReadOutcome::BadRequest,
        }
        let header = header.trim_end();
        if header.is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':') {
            let name = name.trim();
            let value = value.trim();
            if name.eq_ignore_ascii_case("content-length") {
                let Ok(parsed) = value.parse() else {
                    return ReadOutcome::BadRequest;
                };
                length = parsed;
            } else if name.eq_ignore_ascii_case("if-none-match") {
                if !value.is_empty() {
                    if_none_match = Some(value.to_owned());
                }
            } else if name.eq_ignore_ascii_case("connection") {
                if value
                    .split(',')
                    .any(|token| token.trim().eq_ignore_ascii_case("close"))
                {
                    keep_alive = false;
                } else if value
                    .split(',')
                    .any(|token| token.trim().eq_ignore_ascii_case("keep-alive"))
                {
                    keep_alive = true;
                }
            }
        }
    }
    if length > MAX_REQUEST_BYTES {
        return ReadOutcome::BadRequest;
    }
    let mut body = vec![0; length];
    if reader.read_exact(&mut body).is_err() {
        return ReadOutcome::BadRequest;
    }
    let (path, query) = target.split_once('?').unwrap_or((target.as_str(), ""));
    let query = query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            (percent_decode(key), percent_decode(value))
        })
        .collect();
    ReadOutcome::Request(
        Request {
            method,
            path: path.to_owned(),
            query,
            if_none_match,
            body,
        },
        keep_alive,
    )
}

pub(crate) fn read_request(stream: &TcpStream) -> Option<Request> {
    match read_http_request(stream) {
        ReadOutcome::Request(request, _) => Some(request),
        ReadOutcome::Eof | ReadOutcome::BadRequest => None,
    }
}

fn write_reply(
    mut stream: &TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
    keep_alive: bool,
    route_version: Option<&str>,
) -> bool {
    let reason = match status {
        200 => "OK",
        304 => "Not Modified",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let connection = if keep_alive {
        "keep-alive\r\nKeep-Alive: timeout=30"
    } else {
        "close"
    };
    let version_header = route_version
        .map(|version| format!("X-Route-Version: {version}\r\n"))
        .unwrap_or_default();
    let ok = write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
         {version_header}Connection: {connection}\r\n\r\n{body}",
        body.len()
    )
    .and_then(|()| stream.flush())
    .is_ok();
    ok && keep_alive
}

pub(crate) fn reply(stream: &TcpStream, status: u16, content_type: &str, body: &str) {
    let _ = write_reply(stream, status, content_type, body, false, None);
}

fn serve(
    stream: TcpStream,
    registry: Registry,
    table: &Mutex<Table>,
    stop: &AtomicBool,
    conn_id: u64,
    active_streams: &Mutex<HashMap<u64, TcpStream>>,
) {
    struct ActiveGuard<'a> {
        id: u64,
        map: &'a Mutex<HashMap<u64, TcpStream>>,
    }
    impl Drop for ActiveGuard<'_> {
        fn drop(&mut self) {
            self.map
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .remove(&self.id);
        }
    }
    let _guard = ActiveGuard {
        id: conn_id,
        map: active_streams,
    };
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    for served in 0..MAX_KEEPALIVE_REQUESTS {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        if served > 0 && !wait_for_stream_readable(&stream, stop, KEEPALIVE_IDLE_TIMEOUT) {
            return;
        }
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let (request, keep_alive) = match read_http_request(&stream) {
            ReadOutcome::Request(request, keep_alive) => (request, keep_alive),
            ReadOutcome::Eof => return,
            ReadOutcome::BadRequest => {
                let _ = write_reply(&stream, 400, "text/plain", "Bad Request", false, None);
                return;
            }
        };
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let keep_alive = keep_alive
            && served + 1 < MAX_KEEPALIVE_REQUESTS
            && !stop.load(Ordering::Relaxed);
        let (answer, route_version) = match (request.path.as_str(), request.method.as_str()) {
            ("/epd-route", "GET") if registry == Registry::CacheLayouts => {
                let guard = table
                    .lock()
                    .expect("the bootstrap table lock is poisoned");
                (guard.epd_route().map(Some), Some(guard.route_version()))
            }
            ("/health", "GET") => {
                let guard = table
                    .lock()
                    .expect("the bootstrap table lock is poisoned");
                (Ok(None), Some(guard.route_version()))
            }
            ("/route", "PUT") => {
                let mut guard = table
                    .lock()
                    .expect("the bootstrap table lock is poisoned");
                let res = guard.register(registry, &request.body).map(|()| None);
                (res, Some(guard.route_version()))
            }
            ("/route", "GET") => {
                let guard = table
                    .lock()
                    .expect("the bootstrap table lock is poisoned");
                let ver = guard.route_version();
                let is_parallel_info = request.query.get("engine_rank").map(String::as_str)
                    == Some("-1")
                    && request.query.get("target_dp_group").map(String::as_str) == Some("-1");
                if is_parallel_info
                    && request.if_none_match.as_deref() == Some(ver.as_str())
                    && request
                        .query
                        .get("route_version")
                        .is_none_or(|expected| expected == &ver)
                {
                    let cont = write_reply(
                        &stream,
                        304,
                        "text/plain",
                        "",
                        keep_alive,
                        Some(&ver),
                    );
                    if !cont {
                        return;
                    }
                    continue;
                }
                (guard.route(registry, &request.query).map(Some), Some(ver))
            }
            ("/route" | "/health", _) => {
                (Err(Refusal(405, "Method not allowed".to_owned())), None)
            }
            _ => (Err(Refusal(404, "Not Found".to_owned())), None),
        };
        let cont = match answer {
            Ok(None) => write_reply(
                &stream,
                200,
                "text/plain",
                "OK",
                keep_alive,
                route_version.as_deref(),
            ),
            Ok(Some(body)) => write_reply(
                &stream,
                200,
                "application/json",
                &body.to_string(),
                keep_alive,
                route_version.as_deref(),
            ),
            Err(Refusal(status, message)) => {
                if status == 500 {
                    tracing::error!(
                        path = request.path,
                        message,
                        "the bootstrap server refused a request"
                    );
                }
                write_reply(
                    &stream,
                    status,
                    "text/plain",
                    &message,
                    keep_alive,
                    route_version.as_deref(),
                )
            }
        };
        if !cont {
            return;
        }
    }
}

/// Bind `port` on every interface: IPv6 and IPv4 where the host has IPv6,
/// else IPv4.
pub(crate) fn bind(port: u16) -> std::io::Result<TcpListener> {
    TcpListener::bind(SocketAddr::from(([0u16; 8], port)))
        .or_else(|_| TcpListener::bind(SocketAddr::from(([0u8; 4], port))))
}

/// A running bootstrap server.
pub struct BootstrapServer {
    port: u16,
    stop: Arc<AtomicBool>,
    active_streams: Arc<Mutex<HashMap<u64, TcpStream>>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl BootstrapServer {
    /// Bind `port` (0 picks one) and serve `registry` until closed.
    pub fn start(port: u16, registry: Registry) -> std::io::Result<Self> {
        let listener = bind(port)?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let active_streams: Arc<Mutex<HashMap<u64, TcpStream>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let next_conn_id = Arc::new(AtomicU64::new(1));
        let table = Arc::new(Mutex::new(Table {
            instance_id: crate::new_instance_id()?,
            ..Table::default()
        }));
        let thread = {
            let stop = stop.clone();
            let active_streams = active_streams.clone();
            thread::Builder::new()
                .name("ts-bootstrap".to_owned())
                .spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        match listener.accept() {
                            Ok((stream, _)) => {
                                let table = table.clone();
                                let conn_stop = stop.clone();
                                let streams = active_streams.clone();
                                let conn_id = next_conn_id.fetch_add(1, Ordering::Relaxed);
                                let _ = stream.set_nonblocking(false);
                                if let Ok(cloned) = stream.try_clone() {
                                    streams
                                        .lock()
                                        .unwrap_or_else(|error| error.into_inner())
                                        .insert(conn_id, cloned);
                                }
                                let spawned = thread::Builder::new()
                                    .name("ts-bootstrap-conn".to_owned())
                                    .spawn(move || {
                                        serve(stream, registry, &table, &conn_stop, conn_id, &streams)
                                    });
                                if let Err(error) = spawned {
                                    active_streams
                                        .lock()
                                        .unwrap_or_else(|error| error.into_inner())
                                        .remove(&conn_id);
                                    tracing::error!(%error, "cannot serve a bootstrap connection");
                                }
                            }
                            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                                if let Err(error) = wait_for_connection(&listener) {
                                    tracing::warn!(%error, "the bootstrap server failed to wait for accept readiness");
                                    thread::sleep(ACCEPT_POLL);
                                }
                            }
                            Err(error) => {
                                tracing::warn!(%error, "the bootstrap server failed to accept");
                                thread::sleep(ACCEPT_POLL);
                            }
                        }
                    }
                })?
        };
        tracing::info!(port, ?registry, "bootstrap server up");
        Ok(Self {
            port,
            stop,
            active_streams,
            thread: Some(thread),
        })
    }

    /// The bound port.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Stop serving and release the port; idempotent.
    pub fn close(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        let streams: Vec<TcpStream> = self
            .active_streams
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .drain()
            .map(|(_, stream)| stream)
            .collect();
        for stream in streams {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }
}

impl Drop for BootstrapServer {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http;

    const TIMEOUT: Duration = Duration::from_secs(5);

    fn url(server: &BootstrapServer, target: &str) -> String {
        format!("http://127.0.0.1:{}{target}", server.port())
    }

    fn registration(engine_rank: i64, port: i64) -> Value {
        json!({
            "role": "Prefill",
            "world_size": 4,
            "dp_size": 2,
            "rank_ip": "10.0.0.1",
            "rank_port": port,
            "engine_rank": engine_rank,
        })
    }

    #[test]
    fn source_ranks_register_and_are_looked_up() {
        let mut server = BootstrapServer::start(0, Registry::Addresses).unwrap();
        assert!(http::healthy(&url(&server, "/health"), TIMEOUT, TIMEOUT));
        for (rank, port) in [(0, 7000), (3, 7003)] {
            http::put_json(&url(&server, "/route"), &registration(rank, port), TIMEOUT).unwrap();
        }
        let info: Value = serde_json::from_str(
            &http::get_text(
                &url(&server, "/route?engine_rank=-1&target_dp_group=-1"),
                TIMEOUT,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            info,
            json!({"prefill_tp_size": 4, "prefill_dp_size": 2, "prefill_pp_size": 1,
                   "route_version": info["route_version"]})
        );
        // Rank 3 is TP rank 1 of DP group 1.
        let rank: Value = serde_json::from_str(
            &http::get_text(
                &url(&server, "/route?engine_rank=1&target_dp_group=1"),
                TIMEOUT,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(rank, json!({"rank_ip": "10.0.0.1", "rank_port": 7003}));
        let missing = http::get_text(
            &url(&server, "/route?engine_rank=1&target_dp_group=0"),
            TIMEOUT,
        );
        assert!(missing.unwrap_err().starts_with("500"));
        let incomplete = http::get_text(&url(&server, "/route?engine_rank=1"), TIMEOUT);
        assert!(incomplete.unwrap_err().starts_with("400"));
        server.close();
        assert!(!http::healthy(&url(&server, "/health"), TIMEOUT, TIMEOUT));
    }

    #[test]
    fn route_version_changes_after_registration_and_same_address_restart() {
        fn version(server: &BootstrapServer) -> Value {
            let text = http::get_text(
                &url(server, "/route?engine_rank=-1&target_dp_group=-1"),
                TIMEOUT,
            )
            .unwrap();
            serde_json::from_str::<Value>(&text).unwrap()["route_version"].clone()
        }
        let mut server = BootstrapServer::start(0, Registry::Addresses).unwrap();
        http::put_json(&url(&server, "/route"), &registration(0, 7000), TIMEOUT).unwrap();
        let first = version(&server);
        assert_eq!(first, version(&server));
        // Re-registering even the same endpoint invalidates prior registrations.
        http::put_json(&url(&server, "/route"), &registration(0, 7000), TIMEOUT).unwrap();
        let second = version(&server);
        assert_ne!(first, second);
        let port = server.port();
        server.close();
        let replacement = BootstrapServer::start(port, Registry::Addresses).unwrap();
        http::put_json(
            &url(&replacement, "/route"),
            &registration(0, 7000),
            TIMEOUT,
        )
        .unwrap();
        assert_ne!(first, version(&replacement));
        assert_ne!(second, version(&replacement));
    }

    #[cfg(unix)]
    #[test]
    fn accepts_after_idle_without_waiting_for_the_poll_interval() {
        let mut server = BootstrapServer::start(0, Registry::Addresses).unwrap();
        // Enter the WouldBlock wait path once, then issue 4 sequential health
        // requests; sleeping ACCEPT_POLL (50 ms) per idle cycle would exceed
        // 3 * ACCEPT_POLL even under CI jitter, while poll(POLLIN) wakes
        // immediately on each incoming connection.
        thread::sleep(ACCEPT_POLL);
        let started = Instant::now();
        for _ in 0..4 {
            let mut stream = TcpStream::connect(("127.0.0.1", server.port())).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(1)))
                .unwrap();
            stream
                .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            assert!(response.starts_with("HTTP/1.1 200"));
        }
        assert!(started.elapsed() < ACCEPT_POLL * 3);
        server.close();
        assert!(!http::healthy(&url(&server, "/health"), TIMEOUT, TIMEOUT));
    }

    fn layout(page_count: i64) -> String {
        json!({
            "plan": {
                "prefix_granularity": 16,
                "lcm_block_bytes": 64,
                "num_lcm_blocks": page_count - 1,
                "groups": [{"group_id": "kv", "cache_blocks_per_lcm_block": 1,
                            "page_count": page_count}],
                "planes": [{"plane_id": "p0", "bytes_per_lcm_block": 64, "arena_offset_bytes": 0}],
                "fields": [
                    {"group_id": "kv", "field_id": "layer.0.kv", "plane_id": "p0", "shape": [16],
                     "dtype": "bfloat16", "field_offset_bytes": 0, "page_stride_bytes": 64},
                    {"group_id": "kv", "field_id": "layer.1.kv", "plane_id": "p0", "shape": [16],
                     "dtype": "bfloat16", "field_offset_bytes": 32, "page_stride_bytes": 64}
                ],
                "resident_block_bytes": null
            },
            "group_specs": [{"group_id": "kv", "attn_kind": "full_history", "rows_per_page": 16,
                             "entry_stride_tokens": 1, "sliding_window_tokens": null,
                             "replayable": false, "transfer_policy": "full_suffix",
                             "shard_count": 1}],
            "transfer_schema": {"fields": []},
            "field_addresses": null
        })
        .to_string()
    }

    fn cache_registration(engine_rank: i64, layout: &str, stages: Value) -> Value {
        let mut data = registration(engine_rank, 7000 + engine_rank);
        data["pp_size"] = json!(stages.as_array().unwrap().len());
        data["cache_layout"] = json!(layout);
        data["cache_fields_by_stage"] = stages;
        data
    }

    #[test]
    fn embedding_queries_agree_across_the_selected_group_and_fence_route_replacement() {
        use crate::readiness::{serve, Queries};
        use crate::BootstrapInfo;
        use std::sync::atomic::AtomicI8;
        use std::time::Instant;
        let server = BootstrapServer::start(0, Registry::CacheLayouts).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let delayed = Arc::new(AtomicI8::new(0));
        let probes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut registrations = Vec::new();
        for rank in 0..4 {
            let delayed = delayed.clone();
            let probes = probes.clone();
            let endpoint = serve("127.0.0.1", stop.clone(), move |rooms| {
                probes.fetch_add(1, Ordering::Relaxed);
                rooms
                    .iter()
                    .map(|room| match (*room, rank) {
                        (2, 1) => delayed.load(Ordering::Relaxed),
                        (4, 1) => -1,
                        (6, _) => 0,
                        (_, 0 | 1) => 1,
                        _ => -1,
                    })
                    .collect()
            })
            .unwrap();
            let mut r = cache_registration(rank, &layout(8), json!([["layer.0.kv", "layer.1.kv"]]));
            r["epd_readiness"] = json!(endpoint);
            http::put_json(&url(&server, "/route"), &r, TIMEOUT).unwrap();
            registrations.push(r);
        }
        let q = Queries::start(8).unwrap();
        let watch = |room| {
            q.watch(
                room,
                BootstrapInfo {
                    host: "127.0.0.1".into(),
                    port: server.port(),
                    room,
                },
                Instant::now() + TIMEOUT,
            )
            .unwrap()
        };
        let _tickets = [watch(2), watch(4), watch(6)];
        let next = || {
            let start = Instant::now();
            loop {
                if let Some(d) = q.decisions().next() {
                    return d;
                }
                assert!(start.elapsed() < TIMEOUT, "query did not finish");
                thread::sleep(Duration::from_millis(5));
            }
        };
        let (id, _, status) = next();
        assert_eq!(id, 4);
        assert!(status.is_err());
        assert!(probes.load(Ordering::Relaxed) > 1);
        delayed.store(1, Ordering::Relaxed);
        let (id, _, status) = next();
        assert_eq!(id, 2);
        assert!(status.is_ok());
        http::put_json(&url(&server, "/route"), &registrations[1], TIMEOUT).unwrap();
        let (id, _, status) = next();
        assert_eq!(id, 6);
        assert!(status.unwrap_err().contains("route changed"));
        stop.store(true, Ordering::Relaxed);
    }

    #[test]
    fn a_cache_transfer_node_registers_one_layout_and_placement() {
        let server = BootstrapServer::start(0, Registry::CacheLayouts).unwrap();
        let route = url(&server, "/route");
        let stages = json!([["layer.0.kv"], ["layer.1.kv"]]);
        http::put_json(
            &route,
            &cache_registration(0, &layout(8), stages.clone()),
            TIMEOUT,
        )
        .unwrap();
        // Another layout, a placement missing a field, or one whose stage
        // count is not the node's: refused, and nothing recorded.
        for refused in [
            cache_registration(1, &layout(9), stages.clone()),
            cache_registration(1, &layout(8), json!([["layer.0.kv"]])),
            cache_registration(1, &layout(8), json!([["layer.0.kv", "layer.1.kv"]])),
        ] {
            let error = http::put_json(&route, &refused, TIMEOUT).unwrap_err();
            assert!(error.starts_with("500"), "{error}");
        }
        let mut wrong_pp = cache_registration(1, &layout(8), stages.clone());
        wrong_pp["pp_size"] = json!(1);
        assert!(http::put_json(&route, &wrong_pp, TIMEOUT).is_err());
        let lookup = url(&server, "/route?engine_rank=1&target_dp_group=0");
        assert!(http::get_text(&lookup, TIMEOUT).is_err());

        http::put_json(
            &route,
            &cache_registration(1, &layout(8), stages.clone()),
            TIMEOUT,
        )
        .unwrap();
        let info: Value = serde_json::from_str(
            &http::get_text(
                &url(&server, "/route?engine_rank=-1&target_dp_group=-1"),
                TIMEOUT,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(info["prefill_pp_size"], json!(2));
        assert_eq!(info["cache_fields_by_stage"], stages);
        let served =
            Contract::from_wire(info["cache_layout"].as_str().unwrap().as_bytes()).unwrap();
        assert_eq!(served, Contract::from_wire(layout(8).as_bytes()).unwrap());
        assert!(http::get_text(&lookup, TIMEOUT).is_ok());
    }

    #[test]
    fn a_taken_port_is_refused() {
        let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
        assert!(BootstrapServer::start(server.port(), Registry::Addresses).is_err());
    }

    #[test]
    fn bootstrap_supports_http11_keep_alive_and_health_route_version() {
        let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
        let addr = format!("127.0.0.1:{}", server.port());
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        // Send two sequential HTTP/1.1 requests over the same TCP connection.
        for _ in 0..2 {
            stream
                .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            stream.flush().unwrap();
            let mut reader = BufReader::new(&stream);
            let mut status = String::new();
            reader.read_line(&mut status).unwrap();
            assert!(status.starts_with("HTTP/1.1 200 OK"), "{status}");
            let mut has_keep_alive = false;
            let mut has_route_version = false;
            let mut content_len = 0usize;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let trimmed = line.trim_end();
                if trimmed.is_empty() {
                    break;
                }
                if trimmed.eq_ignore_ascii_case("Connection: keep-alive") {
                    has_keep_alive = true;
                } else if let Some(val) = trimmed.strip_prefix("X-Route-Version: ") {
                    assert!(!val.is_empty());
                    has_route_version = true;
                } else if let Some(val) = trimmed.strip_prefix("Content-Length: ") {
                    content_len = val.parse().unwrap();
                }
            }
            let mut body = vec![0u8; content_len];
            reader.read_exact(&mut body).unwrap();
            assert_eq!(body, b"OK");
            assert!(has_keep_alive);
            assert!(has_route_version);
        }
        // Pooled client helper also receives the live route version and detects revision bumps.
        let v1 = http::health_route_version(&url(&server, "/health"), TIMEOUT, TIMEOUT)
            .expect("healthy")
            .expect("route version header");
        http::put_json(&url(&server, "/route"), &registration(0, 7000), TIMEOUT).unwrap();
        let v2 = http::health_route_version(&url(&server, "/health"), TIMEOUT, TIMEOUT)
            .expect("healthy")
            .expect("route version header");
        assert_ne!(v1, v2);
    }
}
