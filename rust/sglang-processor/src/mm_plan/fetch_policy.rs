use std::net::IpAddr;
use std::sync::LazyLock;
use std::time::Duration;

use serde::Deserialize;

#[derive(Deserialize)]
struct AddressPolicy {
    exceptions: Vec<ipnet::IpNet>,
    excluded: Vec<ipnet::IpNet>,
    unicast: Vec<ipnet::IpNet>,
}

static NETWORKS: LazyLock<AddressPolicy> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../../python/sglang/srt/multimodal/media_networks.json"
    ))
    .expect("valid bundled media address policy")
});

pub fn is_public_address(ip: IpAddr) -> bool {
    let ip = ip.to_canonical();
    let matches = |nets: &[ipnet::IpNet]| nets.iter().any(|net| net.contains(&ip));
    matches(&NETWORKS.exceptions) || (matches(&NETWORKS.unicast) && !matches(&NETWORKS.excluded))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaFetchLimits {
    pub max_image_bytes: u64,
    pub max_request_bytes: u64,
    pub max_images: usize,
    pub image_timeout: Duration,
    pub total_timeout: Duration,
    pub max_redirects: usize,
    pub attempts: u32,
}

impl Default for MediaFetchLimits {
    fn default() -> Self {
        Self {
            max_image_bytes: 20 << 20,
            max_request_bytes: 64 << 20,
            max_images: 256,
            image_timeout: Duration::from_secs(20),
            total_timeout: Duration::from_secs(90),
            max_redirects: 5,
            attempts: 4,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn public(address: &str) -> bool {
        is_public_address(address.parse().unwrap())
    }

    #[test]
    fn private_and_special_addresses_are_not_public() {
        for address in [
            "127.0.0.1",
            "10.0.0.1",
            "169.254.169.254",
            "100.64.0.1",
            "::1",
            "::ffff:127.0.0.1",
        ] {
            assert!(!public(address), "{address}");
        }
    }

    #[test]
    fn global_addresses_are_public() {
        for address in ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"] {
            assert!(public(address), "{address}");
        }
    }

    #[test]
    fn default_limits() {
        let limits = MediaFetchLimits::default();
        assert_eq!(limits.max_image_bytes, 20 * 1024 * 1024);
        assert_eq!(limits.max_request_bytes, 64 * 1024 * 1024);
        assert_eq!(limits.attempts, 4);
    }
}
