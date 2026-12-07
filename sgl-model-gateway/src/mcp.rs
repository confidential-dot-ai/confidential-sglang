//! The MCP client: `smg_mcp` with the `mcp` feature, else an inert stand-in
//! with the same API that has no servers and no tools, and fails every
//! connection and tool call.

#[cfg(feature = "mcp")]
pub use smg_mcp::*;

/// A connected MCP server.
#[cfg(feature = "mcp")]
pub type McpClient = rmcp::service::RunningService<rmcp::RoleClient, ()>;

#[cfg(not(feature = "mcp"))]
pub use disabled::*;

#[cfg(not(feature = "mcp"))]
mod disabled {
    use std::{borrow::Cow, collections::HashMap, fmt, sync::Arc, time::Duration};

    use serde::{Deserialize, Serialize};
    use serde_json::{Map, Value};

    /// The error of every MCP operation.
    pub const DISABLED: &str = "MCP support is not compiled in (cargo feature `mcp`)";

    /// No MCP server can be connected, so no value of this type exists.
    #[derive(Debug)]
    pub enum McpClient {}

    #[derive(Debug, thiserror::Error)]
    pub enum McpError {
        #[error("{DISABLED}")]
        Disabled,
    }

    pub type McpResult<T> = Result<T, McpError>;

    #[derive(Debug, Clone, Deserialize, Serialize)]
    pub struct McpConfig {
        pub servers: Vec<McpServerConfig>,
        #[serde(default)]
        pub pool: McpPoolConfig,
        #[serde(default)]
        pub proxy: Option<McpProxyConfig>,
        #[serde(default)]
        pub warmup: Vec<WarmupServer>,
        #[serde(default)]
        pub inventory: InventoryConfig,
    }

    #[derive(Debug, Clone, Default, Deserialize, Serialize)]
    pub struct McpPoolConfig {}

    #[derive(Debug, Clone, Default, Deserialize, Serialize)]
    pub struct McpProxyConfig {}

    #[derive(Debug, Clone, Default, Deserialize, Serialize)]
    pub struct WarmupServer {}

    #[derive(Debug, Clone, Default, Deserialize, Serialize)]
    pub struct InventoryConfig {}

    #[derive(Debug, Clone, Deserialize, Serialize)]
    pub struct McpServerConfig {
        pub name: String,
        #[serde(flatten)]
        pub transport: McpTransport,
        #[serde(default)]
        pub proxy: Option<McpProxyConfig>,
        #[serde(default)]
        pub required: bool,
    }

    #[derive(Clone, Deserialize, Serialize)]
    #[serde(tag = "protocol", rename_all = "lowercase")]
    pub enum McpTransport {
        Stdio {
            command: String,
            #[serde(default)]
            args: Vec<String>,
            #[serde(default)]
            envs: HashMap<String, String>,
        },
        Sse {
            url: String,
            #[serde(skip_serializing_if = "Option::is_none")]
            token: Option<String>,
        },
        Streamable {
            url: String,
            #[serde(skip_serializing_if = "Option::is_none")]
            token: Option<String>,
        },
    }

    /// Leaves out the tokens.
    impl fmt::Debug for McpTransport {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(match self {
                McpTransport::Stdio { .. } => "Stdio",
                McpTransport::Sse { .. } => "Sse",
                McpTransport::Streamable { .. } => "Streamable",
            })
        }
    }

    #[derive(Debug, Clone, Serialize)]
    pub struct Tool {
        pub name: Cow<'static, str>,
        pub description: Option<Cow<'static, str>>,
        pub input_schema: Arc<Map<String, Value>>,
    }

    #[derive(Debug, Clone, Serialize)]
    pub struct CallToolResult {
        pub content: Vec<Value>,
        pub is_error: Option<bool>,
    }

    #[derive(Debug, Default)]
    pub struct ToolInventory {}

    #[derive(Debug, Default)]
    pub struct McpManager {
        inventory: Arc<ToolInventory>,
    }

    impl McpManager {
        pub async fn with_defaults(_config: McpConfig) -> McpResult<Self> {
            Ok(Self::default())
        }

        pub async fn connect_server(
            _config: &McpServerConfig,
            _global_proxy: Option<&McpProxyConfig>,
        ) -> McpResult<McpClient> {
            Err(McpError::Disabled)
        }

        pub async fn load_server_inventory(
            _inventory: &Arc<ToolInventory>,
            _server_key: &str,
            client: &Arc<McpClient>,
        ) {
            match **client {}
        }

        pub fn server_key(config: &McpServerConfig) -> String {
            config.name.clone()
        }

        pub async fn get_or_create_client(
            &self,
            _config: McpServerConfig,
        ) -> McpResult<Arc<McpClient>> {
            Err(McpError::Disabled)
        }

        pub fn register_static_server(&self, _name: String, client: Arc<McpClient>) {
            match *client {}
        }

        pub fn inventory(&self) -> Arc<ToolInventory> {
            Arc::clone(&self.inventory)
        }

        pub fn list_servers(&self) -> Vec<String> {
            Vec::new()
        }

        pub fn list_tools(&self) -> Vec<Tool> {
            Vec::new()
        }

        pub fn list_tools_for_servers(&self, _server_keys: &[String]) -> Vec<Tool> {
            Vec::new()
        }

        pub async fn call_tool<A>(&self, _tool_name: &str, _args: A) -> McpResult<CallToolResult> {
            Err(McpError::Disabled)
        }

        pub fn spawn_background_refresh_all(
            self: Arc<Self>,
            _refresh_interval: Duration,
        ) -> tokio::task::JoinHandle<()> {
            tokio::spawn(async {})
        }
    }
}

#[cfg(all(test, not(feature = "mcp")))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_disabled_manager_has_no_tools() {
        let manager = McpManager::default();
        assert!(manager.list_tools().is_empty());
        assert!(manager.list_servers().is_empty());

        let config = McpServerConfig {
            name: "remote".to_string(),
            transport: McpTransport::Streamable {
                url: "http://127.0.0.1:1/mcp".to_string(),
                token: None,
            },
            proxy: None,
            required: false,
        };
        assert!(manager.get_or_create_client(config).await.is_err());
        assert!(manager.call_tool("search", "{}").await.is_err());
    }
}
