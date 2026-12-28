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

//! The HTTP calls to the bootstrap server ([`crate::bootstrap`]): source
//! ranks register at `PUT /route`; the ranks that read from them look them
//! up at `GET /route` and watch `GET /health`. Plain HTTP; never through a
//! proxy.

use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
    time::Duration,
};

const MAX_IDLE_CONNECTIONS: usize = 64;
const MAX_IDLE_CONNECTIONS_PER_HOST: usize = 8;

/// Failure of a bootstrap HTTP request, keeping the HTTP status when the
/// server answered with one so callers can distinguish route-version conflicts.
#[derive(Debug, Clone)]
pub struct HttpError {
    pub status: Option<u16>,
    pub message: String,
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

fn agent(connect: Duration, read: Duration) -> ureq::Agent {
    static POOL: OnceLock<Mutex<HashMap<(Duration, Duration), ureq::Agent>>> = OnceLock::new();
    let mut pool = POOL
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    pool.entry((connect, read))
        .or_insert_with(|| {
            ureq::AgentBuilder::new()
                .timeout_connect(connect)
                .timeout_read(read)
                .max_idle_connections(MAX_IDLE_CONNECTIONS)
                .max_idle_connections_per_host(MAX_IDLE_CONNECTIONS_PER_HOST)
                .build()
        })
        .clone()
}

fn describe(error: ureq::Error) -> String {
    match error {
        ureq::Error::Status(code, response) => {
            format!("{code}, {}", response.into_string().unwrap_or_default())
        }
        ureq::Error::Transport(transport) => transport.to_string(),
    }
}

fn describe_http(error: ureq::Error) -> HttpError {
    match error {
        ureq::Error::Status(code, response) => HttpError {
            status: Some(code),
            message: format!("{code}, {}", response.into_string().unwrap_or_default()),
        },
        ureq::Error::Transport(transport) => HttpError {
            status: None,
            message: transport.to_string(),
        },
    }
}

/// `PUT url` with a JSON body.
pub fn put_json(url: &str, body: &serde_json::Value, timeout: Duration) -> Result<(), String> {
    agent(timeout, timeout)
        .put(url)
        .send_json(body)
        .map(|_| ())
        .map_err(describe)
}

/// `GET url`'s body, sending `If-None-Match` when `if_none_match` is given.
/// Returns `Ok(None)` when the server answers `304 Not Modified`, avoiding
/// payload serialization and parsing while still validating route freshness
/// over the pooled keep-alive connection.
pub fn get_text_if_changed(
    url: &str,
    if_none_match: Option<&str>,
    timeout: Duration,
) -> Result<Option<String>, HttpError> {
    let mut request = agent(timeout, timeout).get(url);
    if let Some(tag) = if_none_match {
        request = request.set("If-None-Match", tag);
    }
    let response = request.call().map_err(describe_http)?;
    if response.status() == 304 {
        let _ = response.into_string();
        return Ok(None);
    }
    response
        .into_string()
        .map(Some)
        .map_err(|error| HttpError {
            status: None,
            message: error.to_string(),
        })
}

/// `GET url`'s body, preserving HTTP status codes on refusal.
pub fn get_text_with_status(url: &str, timeout: Duration) -> Result<String, HttpError> {
    get_text_if_changed(url, None, timeout).and_then(|body| {
        body.ok_or_else(|| HttpError {
            status: Some(304),
            message: "unexpected 304 Not Modified without If-None-Match".to_owned(),
        })
    })
}

/// `GET url`'s body.
pub fn get_text(url: &str, timeout: Duration) -> Result<String, String> {
    get_text_with_status(url, timeout).map_err(|error| error.message)
}

/// Whether `GET url` answers 200 in time, returning the server's
/// `X-Route-Version` header when present.
pub fn health_route_version(
    url: &str,
    connect: Duration,
    read: Duration,
) -> Option<Option<String>> {
    let response = agent(connect, read).get(url).call().ok()?;
    if response.status() != 200 {
        return None;
    }
    let version = response.header("x-route-version").map(str::to_owned);
    // Drain the tiny body so ureq can return the keep-alive socket to the pool.
    let _ = response.into_string();
    Some(version)
}

/// Whether `GET url` answers 200 in time.
#[cfg(test)]
pub fn healthy(url: &str, connect: Duration, read: Duration) -> bool {
    health_route_version(url, connect, read).is_some()
}
