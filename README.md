# Agentic AI Project — VeloGrid vs MetroMove

## Setup

1. **Install uv** (Windows, PowerShell):
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   Then close and reopen VS Code. Check with `uv --version`.
   (Mac/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`)

2. **Clone the repository and install dependencies:**
   ```
   git clone <repo-link>
   cd Agentic-AI
   uv sync
   ```

3. **Configure the LLM (Groq, free tier):**
   - Create an account at https://console.groq.com → API Keys → Create API Key
   - Copy `.env.example`, rename the copy to `.env`, and paste your key into `LLM_API_KEY`
   - ⚠️ Each team member uses their own key. Never commit the `.env` file.

4. **Test the connection:**
   ```
   uv run python test_llm.py
   ```
   You should see a one-sentence answer about the Nash equilibrium.