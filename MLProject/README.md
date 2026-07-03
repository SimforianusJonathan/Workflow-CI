# MLProject - Workflow CI

Folder ini digunakan untuk Kriteria 3 submission MSML.

Run local:

```bash
cd Workflow-CI/MLProject
pip install -r requirements.txt
mlflow run . --env-manager=local
```

GitHub Actions akan menjalankan `mlflow run` secara otomatis dan menyimpan artifact ke:

- GitHub Actions artifact bernama `mlflow-ci-artifacts`
- Folder `ci_artifacts` yang dicommit kembali ke repository apabila ada perubahan
