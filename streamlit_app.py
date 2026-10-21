"""Entry point of the web app: `uv run streamlit run streamlit_app.py`.

Streamlit adds the folder of the script it runs to `sys.path`. Starting from this
file at the project root, rather than from src/contract_agent/app.py, keeps the
package's modules (config, tools, graph...) from also becoming top-level imports
that could shadow other libraries.
"""

from contract_agent.app import main

main()
