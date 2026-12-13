use std::fmt;

/// Typed errors returned by the `basal` core engine and storage subsystem.
#[derive(Debug)]
pub enum BasalError {
    /// Stored snapshot or WAL configuration does not match the requested engine configuration.
    ConfigMismatch {
        field: &'static str,
        stored: u32,
        requested: u32,
    },
    /// Invalid configuration parameter supplied by the caller.
    InvalidConfig(&'static str),
    /// Invalid input argument (e.g. empty candidates, out-of-range proposed index, oversized payload).
    InvalidInput(String),
    /// Corrupted snapshot or checksum failure.
    CorruptedData(String),
    /// File lock could not be acquired within the configured timeout.
    LockTimeout { timeout_ms: u64 },
    /// Underlying filesystem I/O failure.
    Io(std::io::Error),
    /// JSON parse or schema validation failure.
    Json(String),
}

impl fmt::Display for BasalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConfigMismatch {
                field,
                stored,
                requested,
            } => write!(
                f,
                "config mismatch for {field}: stored={stored}, requested={requested}"
            ),
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::CorruptedData(msg) => write!(f, "corrupted data: {msg}"),
            Self::LockTimeout { timeout_ms } => {
                write!(f, "failed to acquire state lock within {timeout_ms} ms")
            }
            Self::Io(err) => write!(f, "io error: {err}"),
            Self::Json(msg) => write!(f, "json error: {msg}"),
        }
    }
}

impl std::error::Error for BasalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for BasalError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

pub type Result<T> = std::result::Result<T, BasalError>;
