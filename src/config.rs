use std::path::PathBuf;
use std::sync::Arc;
use datafusion::error::Result;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::prelude::{SessionConfig, SessionContext};

#[derive(Clone, Debug, Default)]
pub struct ExecutionConfig {
    pub memory_limit_bytes: Option<usize>,
    pub temp_dirs: Option<Vec<PathBuf>>,
    pub spill_compression: Option<String>,
    pub max_temp_size: Option<usize>,
    pub ballista_scheduler_url: Option<String>,
}

impl ExecutionConfig {
    /// Builds a DataFusion SessionContext based on the config.
    /// If `ballista_scheduler_url` is specified, it connects to a remote Ballista cluster.
    /// Otherwise, it initializes a local SessionContext configured with memory limits and disk spilling.
    pub async fn build_context(&self) -> Result<SessionContext> {
        if let Some(ref scheduler_url) = self.ballista_scheduler_url {
            use ballista::prelude::*;
            // Initialize remote Ballista context
            let ctx = SessionContext::remote(scheduler_url).await?;
            Ok(ctx)
        } else {
            let mut session_config = SessionConfig::new();

            // Configure spill compression if requested
            if let Some(ref compression) = self.spill_compression {
                session_config = session_config.set_str("datafusion.execution.spill_compression", compression);
            }

            let mut builder = RuntimeEnvBuilder::new();

            // Set up local memory limit pool
            if let Some(limit) = self.memory_limit_bytes {
                builder = builder.with_memory_pool(Arc::new(GreedyMemoryPool::new(limit)));
            }

            // Set up disk manager temp file path
            if let Some(ref dirs) = self.temp_dirs {
                if !dirs.is_empty() {
                    builder = builder.with_temp_file_path(dirs[0].clone());
                }
            }

            if let Some(max_size) = self.max_temp_size {
                session_config = session_config.set_str(
                    "datafusion.execution.max_temp_directory_size",
                    &max_size.to_string(),
                );
            }

            let runtime = Arc::new(builder.build()?);
            Ok(SessionContext::new_with_config_rt(session_config, runtime))
        }
    }
}
