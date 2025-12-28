from flask import Flask, render_template

app = Flask(__name__)

APPS = {
    "linear": "http://localhost:8501",
    "polynomial": "http://localhost:8502",
    "ridge": "http://localhost:8503",
    "lasso": "http://localhost:8504",
    "elasticnet": "http://localhost:8505",
}

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/app/<name>")
def open_app(name):
    return render_template("viewer.html", url=APPS[name])

if __name__ == "__main__":
    app.run(port=5000, debug=True)
