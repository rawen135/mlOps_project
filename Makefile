mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000

train:
	python -c "import model_pipeline as mp; df, X, scaler = mp.prepare_data(); model = mp.train_model(X, k=4); mp.evaluate_model(model, X); mp.save_model(model, scaler); mp.export_clusters(df, model.labels_)"
