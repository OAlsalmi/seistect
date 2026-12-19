use seis_io::BrickedError;
use thiserror::Error;

/// Unified error type across all SeisTect kernels, operators, plugins, and background jobs.
#[derive(Debug, Error)]
pub enum OpError {
    #[error("Operation cancelled")]
    Cancelled,

    #[error("Validation failed: {0}")]
    Validation(String),

    #[error("Missing required input '{0}'")]
    MissingInput(String),

    #[error("Invalid parameter '{key}': {message}")]
    InvalidParam { key: String, message: String },

    #[error("Operator '{0}' not found in registry")]
    NotFound(String),

    #[error("No compatible backend available for '{operator}': {reason}")]
    BackendUnavailable { operator: String, reason: String },

    #[error("Backend '{backend}' failed (code {code}): {message}")]
    BackendFault {
        backend: String,
        code: i32,
        message: String,
    },

    #[error("Plugin load error: {0}")]
    PluginLoad(String),

    #[error("I/O error: {0}")]
    Io(String),

    #[error("Operator panicked: {0}")]
    Panic(String),
}

impl OpError {
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}

impl From<BrickedError> for OpError {
    fn from(err: BrickedError) -> Self {
        match err {
            BrickedError::Cancelled => Self::Cancelled,
            other => Self::Io(other.to_string()),
        }
    }
}

impl From<std::io::Error> for OpError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

impl From<String> for OpError {
    fn from(msg: String) -> Self {
        if msg.eq_ignore_ascii_case("cancelled")
            || msg.to_ascii_lowercase().contains("cancelled")
        {
            Self::Cancelled
        } else {
            Self::Validation(msg)
        }
    }
}
