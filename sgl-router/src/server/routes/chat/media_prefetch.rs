use crate::discovery::ModelId;
use crate::off_worker;
use crate::server::app_context::AppContext;
use base64::Engine as _;
use bytes::Bytes;
use futures::future::try_join_all;
use reqwest::header::CONTENT_TYPE;
use reqwest::Url;
use serde_json::Value;
use sglang_processor::mm_plan::{is_public_address, MediaFetchLimits};
use sglang_processor::RemoteImageInlining;
use std::collections::{HashMap, HashSet};
use std::error::Error as StdError;
use std::fmt;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const FIRST_BACKOFF: Duration = Duration::from_millis(100);
const MAX_BACKOFF: Duration = Duration::from_secs(1);

pub(super) async fn inline_remote_images(ctx: &AppContext, body: Bytes) -> Bytes {
    let model = ModelId(ctx.config.model.id.clone());
    let Some(inlining) = ctx
        .preprocessor
        .tokenizers()
        .remote_image_inlining(&model.0)
    else {
        return body;
    };
    if super::model_image_planner(ctx, &model).is_none()
        || !off_worker::run_for_body(body.len(), || mentions_remote_image(&body))
    {
        return body;
    }
    match inline(&body, &MediaFetchLimits::default(), inlining).await {
        Ok(inlined) => {
            tracing::debug!(
                images = inlined.images,
                distinct = inlined.distinct,
                bytes = inlined.bytes,
                fetch_ms = inlined.fetch_ms,
                "mm_prefetch"
            );
            inlined.body
        }
        Err(reason) if leaves_images_remote(reason) => {
            tracing::info!(reason, "mm_prefetch skipped");
            body
        }
        Err(reason) => {
            tracing::debug!(reason, "mm_prefetch skipped");
            body
        }
    }
}

fn leaves_images_remote(reason: &str) -> bool {
    !matches!(
        reason,
        "invalid_json" | "no_messages" | "ineligible_part" | "ineligible_url" | "no_remote_image"
    )
}

struct Inlined {
    body: Bytes,
    images: usize,
    distinct: usize,
    bytes: u64,
    fetch_ms: u64,
}

struct Fetched {
    mime: String,
    bytes: Vec<u8>,
}

impl Fetched {
    fn data_url(&self) -> String {
        let mut url =
            String::with_capacity(self.mime.len() + 13 + self.bytes.len().div_ceil(3) * 4);
        url.push_str("data:");
        url.push_str(&self.mime);
        url.push_str(";base64,");
        base64::engine::general_purpose::STANDARD.encode_string(&self.bytes, &mut url);
        url
    }
}

enum Failure {
    Retry(&'static str),
    Stop(&'static str),
}

struct Charge<'a> {
    budget: &'a AtomicU64,
    charged: u64,
}

impl<'a> Charge<'a> {
    fn new(budget: &'a AtomicU64) -> Self {
        Self { budget, charged: 0 }
    }

    fn remaining(&self) -> u64 {
        self.budget.load(Ordering::Acquire)
    }

    fn take(&mut self, bytes: u64) -> bool {
        let taken = self
            .budget
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(bytes)
            })
            .is_ok();
        if taken {
            self.charged += bytes;
        }
        taken
    }

    fn keep(mut self) {
        self.charged = 0;
    }
}

impl Drop for Charge<'_> {
    fn drop(&mut self) {
        if self.charged > 0 {
            self.budget.fetch_add(self.charged, Ordering::AcqRel);
        }
    }
}

#[derive(Debug)]
struct BlockedAddress;

impl fmt::Display for BlockedAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("media address is not public")
    }
}

impl StdError for BlockedAddress {}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

fn mentions_remote_image(body: &[u8]) -> bool {
    contains(body, b"image_url") && (contains(body, b"http:") || contains(body, b"https:"))
}

async fn inline(
    body: &Bytes,
    limits: &MediaFetchLimits,
    inlining: RemoteImageInlining,
) -> Result<Inlined, &'static str> {
    let (mut value, remote) = off_worker::run_for_body(body.len(), || {
        let value: Value = serde_json::from_slice(body).map_err(|_| "invalid_json")?;
        let remote = remote_image_urls(&value, limits.max_images)?;
        Ok::<_, &'static str>((value, remote))
    })?;
    if !remote.iter().all(|url| inlining.allows_url(url)) {
        return Err("url_not_inlinable");
    }
    let mut seen = HashSet::new();
    let distinct: Vec<&str> = remote
        .iter()
        .map(String::as_str)
        .filter(|url| seen.insert(*url))
        .collect();
    for url in &distinct {
        check_url(url)?;
    }
    let client = client(limits).ok_or("client_unavailable")?;
    let started = Instant::now();
    let budget = AtomicU64::new(limits.max_request_bytes);
    let downloads = try_join_all(
        distinct
            .iter()
            .map(|url| fetch_image(client, url, limits, &budget)),
    );
    let fetched = tokio::time::timeout(limits.total_timeout, downloads)
        .await
        .map_err(|_| "total_timeout")??;
    let fetch_ms = started.elapsed().as_millis() as u64;
    if !fetched
        .iter()
        .all(|image| inlining.allows_mime(&image.mime))
    {
        return Err("mime_not_inlinable");
    }
    let sizes: HashMap<&str, u64> = distinct
        .iter()
        .copied()
        .zip(fetched.iter().map(|image| image.bytes.len() as u64))
        .collect();
    let bytes: u64 = remote
        .iter()
        .map(|url| sizes.get(url.as_str()).copied().unwrap_or(0))
        .sum();
    if bytes > limits.max_request_bytes {
        return Err("request_too_large");
    }
    let rewritten_len = body.len().saturating_add(bytes as usize);
    let rewritten = off_worker::run_for_body(rewritten_len, || {
        let data_urls: HashMap<String, String> = distinct
            .iter()
            .zip(&fetched)
            .map(|(url, image)| (url.to_string(), image.data_url()))
            .collect();
        rewrite_remote_images(&mut value, &data_urls);
        serde_json::to_vec(&value).map_err(|_| "serialize_failed")
    })?;
    Ok(Inlined {
        body: Bytes::from(rewritten),
        images: remote.len(),
        distinct: distinct.len(),
        bytes,
        fetch_ms,
    })
}

fn plain_image_url(part: &Value) -> Option<&str> {
    let part = part.as_object()?;
    if part.len() != 2 || part.get("type")?.as_str()? != "image_url" {
        return None;
    }
    let image = part.get("image_url")?.as_object()?;
    if image.len() != 1 {
        return None;
    }
    image.get("url")?.as_str()
}

fn is_remote(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

fn remote_image_urls(value: &Value, max_images: usize) -> Result<Vec<String>, &'static str> {
    let messages = value["messages"].as_array().ok_or("no_messages")?;
    let mut images = 0usize;
    let mut remote = Vec::new();
    for message in messages {
        let Some(parts) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for part in parts {
            if part["type"] == "text" {
                continue;
            }
            let url = plain_image_url(part).ok_or("ineligible_part")?;
            images += 1;
            if is_remote(url) {
                remote.push(url.to_string());
            } else if !url.starts_with("data:") {
                return Err("ineligible_url");
            }
        }
    }
    if images > max_images {
        return Err("too_many_images");
    }
    if remote.is_empty() {
        return Err("no_remote_image");
    }
    Ok(remote)
}

fn rewrite_remote_images(value: &mut Value, data_urls: &HashMap<String, String>) {
    let Some(messages) = value.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for message in messages {
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in parts {
            let Some(url) = part
                .get_mut("image_url")
                .and_then(|image| image.get_mut("url"))
            else {
                continue;
            };
            if let Some(data_url) = url.as_str().and_then(|source| data_urls.get(source)) {
                *url = Value::String(data_url.clone());
            }
        }
    }
}

fn literal_host_allowed(url: &Url) -> bool {
    match url.host() {
        Some(url::Host::Ipv4(ip)) => is_public_address(IpAddr::V4(ip)),
        Some(url::Host::Ipv6(ip)) => is_public_address(IpAddr::V6(ip)),
        Some(url::Host::Domain(_)) => true,
        None => false,
    }
}

fn check_url(source: &str) -> Result<(), &'static str> {
    let url = Url::parse(source).map_err(|_| "invalid_url")?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err("invalid_url");
    }
    if !literal_host_allowed(&url) {
        return Err("blocked_address");
    }
    Ok(())
}

fn mime_from_content_type(content_type: Option<&str>) -> Option<String> {
    let essence = content_type?.split(';').next()?.trim().to_ascii_lowercase();
    (essence.starts_with("image/") && essence.len() > "image/".len()).then_some(essence)
}

fn sniff_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        "image/gif"
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.starts_with(b"BM") {
        "image/bmp"
    } else {
        "application/octet-stream"
    }
}

struct PublicResolver;

impl reqwest::dns::Resolve for PublicResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(resolve_public(name.as_str().to_owned()))
    }
}

async fn resolve_public(
    host: String,
) -> Result<reqwest::dns::Addrs, Box<dyn StdError + Send + Sync>> {
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
    if addrs.is_empty() {
        return Err("media host has no addresses".into());
    }
    if !addrs.iter().all(|addr| is_public_address(addr.ip())) {
        return Err(BlockedAddress.into());
    }
    let addrs: reqwest::dns::Addrs = Box::new(addrs.into_iter());
    Ok(addrs)
}

fn follow_public(
    attempt: reqwest::redirect::Attempt<'_>,
    max_redirects: usize,
) -> reqwest::redirect::Action {
    if attempt.previous().len() > max_redirects {
        return attempt.error("too many media redirects");
    }
    if !matches!(attempt.url().scheme(), "http" | "https") {
        return attempt.error("media redirect is not http(s)");
    }
    if !literal_host_allowed(attempt.url()) {
        return attempt.error(BlockedAddress);
    }
    attempt.follow()
}

fn client(limits: &MediaFetchLimits) -> Option<&'static reqwest::Client> {
    static CLIENT: OnceLock<Option<reqwest::Client>> = OnceLock::new();
    let max_redirects = limits.max_redirects;
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .no_proxy()
                .user_agent(concat!("sgl-router/", env!("CARGO_PKG_VERSION")))
                .dns_resolver(Arc::new(PublicResolver))
                .redirect(reqwest::redirect::Policy::custom(move |attempt| {
                    follow_public(attempt, max_redirects)
                }))
                .connect_timeout(CONNECT_TIMEOUT)
                .build()
                .ok()
        })
        .as_ref()
}

fn blocked(error: &reqwest::Error) -> bool {
    let mut source = Some(error as &(dyn StdError + 'static));
    while let Some(current) = source {
        if current.is::<BlockedAddress>() {
            return true;
        }
        source = current.source();
    }
    false
}

fn classify(error: reqwest::Error) -> Failure {
    if blocked(&error) {
        Failure::Stop("blocked_address")
    } else if error.is_redirect() {
        Failure::Stop("redirect_rejected")
    } else if error.is_builder() {
        Failure::Stop("invalid_request")
    } else if error.is_timeout() {
        Failure::Retry("timeout")
    } else if error.is_connect() {
        Failure::Retry("connect_error")
    } else {
        Failure::Retry("transport_error")
    }
}

async fn fetch_once(
    client: &reqwest::Client,
    url: &str,
    max_bytes: u64,
    budget: &AtomicU64,
) -> Result<Fetched, Failure> {
    let mut charge = Charge::new(budget);
    let mut response = client.get(url).send().await.map_err(classify)?;
    let status = response.status();
    if status.is_server_error() {
        return Err(Failure::Retry("http_5xx"));
    }
    if !status.is_success() {
        return Err(Failure::Stop("http_status"));
    }
    if response.content_length().is_some_and(|len| len > max_bytes) {
        return Err(Failure::Stop("image_too_large"));
    }
    if response
        .content_length()
        .is_some_and(|len| len > charge.remaining())
    {
        return Err(Failure::Stop("request_too_large"));
    }
    let mime = mime_from_content_type(
        response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
    );
    let capacity = response.content_length().unwrap_or(0).min(max_bytes);
    let mut bytes = Vec::with_capacity(capacity as usize);
    while let Some(chunk) = response.chunk().await.map_err(classify)? {
        if (bytes.len() + chunk.len()) as u64 > max_bytes {
            return Err(Failure::Stop("image_too_large"));
        }
        if !charge.take(chunk.len() as u64) {
            return Err(Failure::Stop("request_too_large"));
        }
        bytes.extend_from_slice(&chunk);
    }
    charge.keep();
    let mime = mime.unwrap_or_else(|| sniff_mime(&bytes).to_string());
    Ok(Fetched { mime, bytes })
}

async fn fetch_image(
    client: &reqwest::Client,
    url: &str,
    limits: &MediaFetchLimits,
    budget: &AtomicU64,
) -> Result<Fetched, &'static str> {
    let attempts = limits.attempts.max(1);
    let mut backoff = FIRST_BACKOFF;
    let mut attempt = 1;
    loop {
        let outcome = tokio::time::timeout(
            limits.image_timeout,
            fetch_once(client, url, limits.max_image_bytes, budget),
        )
        .await
        .unwrap_or(Err(Failure::Retry("image_timeout")));
        match outcome {
            Ok(fetched) => return Ok(fetched),
            Err(Failure::Retry(_)) if attempt < attempts => {
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_BACKOFF);
                attempt += 1;
            }
            Err(Failure::Retry(reason) | Failure::Stop(reason)) => return Err(reason),
        }
    }
}
