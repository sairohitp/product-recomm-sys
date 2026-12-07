## Product Recommendation System

Flask web app that recommends products from user ratings using cosine similarity with pandas and scikit-learn.

- Project page: https://sairohitp.github.io/product-recomm-sys/
- All projects: https://sairohitp.github.io/portfolio/

### Features

- Ratings dataset in ratings.csv
- Recommendations served by Flask
- HTML templates and styles

### Tech stack

Python, Flask, pandas and scikit-learn.

### Run locally

| Task | Command |
|---|---|
| Build the project page | `make site` |
| Preview the project page | `make serve`, then visit http://localhost:8000 |
| Run the tests | `make test` |
| Run in Docker | `make docker`, then visit http://localhost:8080 |

### Project structure

| Path | Contents |
|---|---|
| `COC.md` | Code of conduct |
| `Contributing.md` | Contribution guide |
| `LICENSE.md` | License |
| `product_recommendation_system_using Flask.py` | File |
| `ratings.csv` | File |
| `static` | Folder |
| `templates` | Folder |

### License

See [LICENSE.md](LICENSE.md).
