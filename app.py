"""Ponto de entrada compatível com o comando padrão do Render (gunicorn app:server)."""
from dashboard import app, server

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
