$env:PYTHONPATH = "$PSScriptRoot\.wheelsite"
$python = "C:\Users\chhat\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

& $python -m streamlit run "$PSScriptRoot\app.py" `
  --global.developmentMode false `
  --server.headless true `
  --server.port 8501
