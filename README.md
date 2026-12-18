# Workflow-CI

Workflow CI untuk re-training model **Telco Customer Churn** memakai MLflow Project dan GitHub Actions.

```
MLProject/
  MLProject                      definisi entry point
  conda.yaml                     environment
  modelling.py                   training (autolog)
  telco_churn_preprocessing/     data siap latih
  docker_hub_link.txt            tautan image di Docker Hub
.github/workflows/ci.yml         pipeline: train -> simpan artefak -> build & push Docker image
artifacts/                       artefak tiap run (dibuat otomatis oleh CI)
```

Secrets yang harus dibuat di Settings > Secrets and variables > Actions:
`DOCKERHUB_USERNAME` dan `DOCKERHUB_TOKEN` (access token Docker Hub).

Pemakaian image:

```
docker pull <DOCKERHUB_USERNAME>/telco-churn-model:latest
docker run -p 5005:8080 <DOCKERHUB_USERNAME>/telco-churn-model:latest
```
