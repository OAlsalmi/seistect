use std::collections::HashMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Active embedded chat backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    /// Zero-dependency in-process Rust LLM agent loop + direct `AgentCommand` + external MCP client.
    NativeRust,
    /// External coding/agent harness spoken to via Agent Client Protocol (ACP) over stdio.
    AcpHarness,
}

impl BackendKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::NativeRust => "Native Rust",
            Self::AcpHarness => "ACP Harness",
        }
    }
}

/// Supported LLM API wire formats for the Native Rust backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmProvider {
    /// OpenAI Chat Completions API (works with OpenAI, OpenRouter, Ollama, LM Studio, vLLM, DeepSeek).
    OpenAiCompatible,
    /// Anthropic Messages API (`/v1/messages`).
    Anthropic,
    /// Google Gemini REST SSE API (`streamGenerateContent?alt=sse`).
    Gemini,
}

impl LlmProvider {
    pub const ALL: [LlmProvider; 3] = [
        LlmProvider::OpenAiCompatible,
        LlmProvider::Anthropic,
        LlmProvider::Gemini,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::OpenAiCompatible => "OpenAI / Compat",
            Self::Anthropic => "Anthropic",
            Self::Gemini => "Gemini",
        }
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            Self::OpenAiCompatible => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com",
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::OpenAiCompatible => "gpt-4o",
            Self::Anthropic => "claude-sonnet-4-20250514",
            Self::Gemini => "gemini-2.5-flash",
        }
    }

    pub fn env_key_candidates(self) -> &'static [&'static str] {
        match self {
            Self::OpenAiCompatible => &["OPENAI_API_KEY", "OPENROUTER_API_KEY"],
            Self::Anthropic => &["ANTHROPIC_API_KEY"],
            Self::Gemini => &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        }
    }
}

/// Built-in ACP harness presets (cross-platform on Windows + Unix).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcpPreset {
    OpenCode,
    PiAcp,
    ClaudeCode,
    Codex,
    GeminiCli,
    Custom,
}

impl AcpPreset {
    pub const ALL: [AcpPreset; 6] = [
        AcpPreset::OpenCode,
        AcpPreset::PiAcp,
        AcpPreset::ClaudeCode,
        AcpPreset::Codex,
        AcpPreset::GeminiCli,
        AcpPreset::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::OpenCode => "OpenCode",
            Self::PiAcp => "Pi (ACP)",
            Self::ClaudeCode => "Claude Code",
            Self::Codex => "Codex",
            Self::GeminiCli => "Gemini CLI",
            Self::Custom => "Custom ACP",
        }
    }

    pub fn default_command_and_args(self) -> (&'static str, Vec<String>) {
        match self {
            Self::OpenCode => ("opencode", vec!["acp".into()]),
            Self::PiAcp => ("pi-acp", Vec::new()),
            Self::ClaudeCode => ("claude-code-acp", Vec::new()),
            Self::Codex => ("codex-acp", Vec::new()),
            Self::GeminiCli => ("gemini", vec!["--experimental-acp".into()]),
            Self::Custom => ("", Vec::new()),
        }
    }

    /// Optional `npx` fallback args when the standalone ACP adapter binary is not globally on PATH
    /// (works on Windows via `npx.cmd` as well as Linux/macOS).
    pub fn npx_fallback_args(self) -> Option<Vec<String>> {
        match self {
            Self::OpenCode => Some(vec!["-y".into(), "opencode-ai".into(), "acp".into()]),
            Self::PiAcp => Some(vec!["-y".into(), "pi-acp".into()]),
            Self::ClaudeCode => Some(vec!["-y".into(), "@zed-industries/claude-code-acp".into()]),
            Self::Codex => Some(vec!["-y".into(), "@zed-industries/codex-acp".into()]),
            Self::GeminiCli => Some(vec![
                "-y".into(),
                "@google/gemini-cli".into(),
                "--experimental-acp".into(),
            ]),
            Self::Custom => None,
        }
    }

    /// Resolve an executable + args for this preset, automatically falling back to `npx -y <pkg>`
    /// when the direct adapter binary isn't globally installed (e.g. `pi-acp`, `claude-code-acp`).
    pub fn resolve_launch(&self) -> Result<(String, Vec<String>, bool), String> {
        let (direct_cmd, direct_args) = self.default_command_and_args();
        if !direct_cmd.is_empty() && which::which(direct_cmd).is_ok() {
            return Ok((direct_cmd.to_string(), direct_args, false));
        }
        if let Some(npx_args) = self.npx_fallback_args()
            && which::which("npx").is_ok()
        {
            return Ok(("npx".to_string(), npx_args, true));
        }
        if direct_cmd.is_empty() {
            return Err("Custom ACP command is empty. Enter a command in Chat Settings.".into());
        }
        Err(format!(
            "Could not find '{direct_cmd}' (or 'npx' fallback) on PATH. Install it or set a custom ACP command in Chat Settings."
        ))
    }
}

/// Transport configuration for an external MCP server attached to the agent chat.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum McpTransportConfig {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: HashMap<String, String>,
        #[serde(default)]
        cwd: Option<String>,
    },
    Http {
        url: String,
        #[serde(default)]
        headers: HashMap<String, String>,
    },
}

/// User-configured external MCP server entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub transport: McpTransportConfig,
}

fn default_true() -> bool {
    true
}

fn default_max_tokens() -> u32 {
    4096
}

fn default_temperature() -> f32 {
    0.2
}

/// Persistent cross-platform configuration for the embedded SeisTect Agent Chat.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatConfig {
    pub active_backend: BackendKind,
    pub provider: LlmProvider,
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    pub model: String,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// When false, mutating tools pause and ask for user permission in the chat UI.
    #[serde(default = "default_true")]
    pub auto_approve_mutating: bool,
    /// When false (default), uses progressive tool loading (`seistect_discover_tools`) to save tokens.
    #[serde(default)]
    pub load_all_tools: bool,
    #[serde(default = "default_acp_preset")]
    pub acp_preset: AcpPreset,
    #[serde(default)]
    pub acp_command: String,
    #[serde(default)]
    pub acp_args: Vec<String>,
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
}

fn default_acp_preset() -> AcpPreset {
    AcpPreset::OpenCode
}

impl Default for ChatConfig {
    fn default() -> Self {
        let provider = Self::detect_default_provider();
        let (active_backend, acp_preset) = Self::detect_default_backend();
        let (acp_cmd, acp_args) = acp_preset.default_command_and_args();
        Self {
            active_backend,
            provider,
            base_url: provider.default_base_url().to_string(),
            api_key: String::new(),
            model: provider.default_model().to_string(),
            max_tokens: default_max_tokens(),
            temperature: default_temperature(),
            auto_approve_mutating: false,
            load_all_tools: false,
            acp_preset,
            acp_command: acp_cmd.to_string(),
            acp_args,
            mcp_servers: Vec::new(),
        }
    }
}

impl ChatConfig {
    /// ACP-First detection: prefer installed ACP harnesses (`OpenCode`, `Pi`, `Claude`, `Codex`,
    /// `Gemini`) out of the box, falling back gracefully to `NativeRust` when none are on PATH.
    fn detect_default_backend() -> (BackendKind, AcpPreset) {
        let order = [
            AcpPreset::OpenCode,
            AcpPreset::PiAcp,
            AcpPreset::ClaudeCode,
            AcpPreset::Codex,
            AcpPreset::GeminiCli,
        ];
        for preset in order {
            let (cmd, _) = preset.default_command_and_args();
            if !cmd.is_empty() && which::which(cmd).is_ok() {
                return (BackendKind::AcpHarness, preset);
            }
        }
        (BackendKind::NativeRust, AcpPreset::OpenCode)
    }

    fn detect_default_provider() -> LlmProvider {
        if std::env::var("ANTHROPIC_API_KEY").is_ok_and(|v| !v.trim().is_empty()) {
            LlmProvider::Anthropic
        } else if std::env::var("GEMINI_API_KEY")
            .or_else(|_| std::env::var("GOOGLE_API_KEY"))
            .is_ok_and(|v| !v.trim().is_empty())
        {
            LlmProvider::Gemini
        } else {
            LlmProvider::OpenAiCompatible
        }
    }

    /// Resolve effective API key (explicit config takes precedence over environment variables).
    pub fn resolved_api_key(&self) -> String {
        let trimmed = self.api_key.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
        for var in self.provider.env_key_candidates() {
            if let Ok(val) = std::env::var(var) {
                let t = val.trim();
                if !t.is_empty() {
                    return t.to_string();
                }
            }
        }
        String::new()
    }

    /// Resolve the ACP executable + args for the selected preset or custom override.
    /// When a preset's default binary (like `pi-acp`) is not globally installed on PATH,
    /// transparently falls back to `npx -y <adapter-pkg>` if `npx` is available.
    pub fn resolved_acp_command(&self) -> Result<(String, Vec<String>, bool), String> {
        let trimmed = self.acp_command.trim();
        let (default_cmd, default_args) = self.acp_preset.default_command_and_args();

        // If user selected a built-in preset and left its default command untouched (or empty),
        // use smart resolution with `npx` fallback.
        if self.acp_preset != AcpPreset::Custom
            && (trimmed.is_empty()
                || (trimmed == default_cmd && self.acp_args == default_args))
        {
            return self.acp_preset.resolve_launch();
        }

        if trimmed.is_empty() {
            return Err(
                "ACP command is empty. Select a preset or enter a command in Chat Settings.".into(),
            );
        }
        Ok((trimmed.to_string(), self.acp_args.clone(), false))
    }

    /// Cross-platform config file path (`%APPDATA%\SeisTect\agent_chat.json` on Windows,
    /// `~/.config/SeisTect/agent_chat.json` on Linux, `~/Library/Application Support/SeisTect/agent_chat.json` on macOS).
    pub fn config_path() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("SeisTect")
            .join("agent_chat.json")
    }

    /// Load saved config or return sensible defaults.
    pub fn load_or_default() -> Self {
        let path = Self::config_path();
        if let Ok(raw) = std::fs::read_to_string(&path)
            && let Ok(cfg) = serde_json::from_str::<ChatConfig>(&raw)
        {
            return cfg;
        }
        Self::default()
    }

    /// Save config to disk, creating parent directories if needed.
    pub fn save(&self) -> Result<(), String> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("Create config dir failed: {e}"))?;
        }
        let body =
            serde_json::to_string_pretty(self).map_err(|e| format!("Serialize config failed: {e}"))?;
        std::fs::write(&path, body).map_err(|e| format!("Write {} failed: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_config_roundtrips_json_with_mcp_servers() {
        let mut cfg = ChatConfig::default();
        cfg.active_backend = BackendKind::AcpHarness;
        cfg.acp_preset = AcpPreset::PiAcp;
        cfg.mcp_servers.push(McpServerConfig {
            name: "filesystem".into(),
            enabled: true,
            transport: McpTransportConfig::Stdio {
                command: "npx".into(),
                args: vec!["-y".into(), "@modelcontextprotocol/server-filesystem".into()],
                env: HashMap::new(),
                cwd: None,
            },
        });
        cfg.mcp_servers.push(McpServerConfig {
            name: "remote-geo".into(),
            enabled: false,
            transport: McpTransportConfig::Http {
                url: "http://127.0.0.1:8080/mcp".into(),
                headers: HashMap::from([("Authorization".into(), "Bearer test".into())]),
            },
        });
        let raw = serde_json::to_string_pretty(&cfg).unwrap();
        let parsed: ChatConfig = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed.active_backend, BackendKind::AcpHarness);
        assert_eq!(parsed.mcp_servers.len(), 2);
        assert_eq!(parsed.mcp_servers[0].name, "filesystem");
    }
}
