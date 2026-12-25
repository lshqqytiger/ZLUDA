pub use log;
use std::{env, sync};

static INITIALIZATION: sync::Once = sync::Once::new();

pub struct Logger(pub bool);

impl Logger {
    #[inline(always)]
    fn initialize(component: &str) -> Self {
        INITIALIZATION.call_once(|| {
            let env = env_logger::Env::new()
                .filter_or("ZLUDA_LOG_LEVEL", "warn")
                .write_style_or("ZLUDA_LOG_STYLE", "auto");
            env_logger::init_from_env(env);
        });

        let env = env::var("ZLUDA_LOG").unwrap_or("".to_string());
        let mut env = env.split(",");
        Self(env.any(|s| s == component))
    }

    pub fn zluda() -> Logger {
        Self::initialize("zluda")
    }

    pub fn comgr() -> Logger {
        Self::initialize("comgr")
    }

    pub fn ptx() -> Logger {
        Self::initialize("ptx")
    }
}

#[macro_export]
macro_rules! warn {
    ($logger:expr, $($arg:tt)*) => {
        if $logger.0 {
            $crate::log::warn!($($arg)*);
        }
    };
}

#[macro_export]
macro_rules! info {
    ($logger:expr, $($arg:tt)*) => {
        if $logger.0 {
            $crate::log::info!($($arg)*);
        }
    };
}

#[macro_export]
macro_rules! debug {
    ($logger:expr, $($arg:tt)*) => {
        if $logger.0 {
            $crate::log::debug!($($arg)*);
        }
    };
}
