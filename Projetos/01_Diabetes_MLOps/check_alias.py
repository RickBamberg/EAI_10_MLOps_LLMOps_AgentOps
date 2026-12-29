from mlflow.tracking import MlflowClient

client = MlflowClient()
rm = client.get_registered_model("Diabetes_RF")
print("aliases:", rm.aliases)
versions = client.search_model_versions("name='Diabetes_RF'")
print("versions:", [(v.version, v.status) for v in versions])
