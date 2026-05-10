from xgboost import XGBClassifier

# Function to create model
def create_model(config):
	model_config = config["model"] 

	model = XGBClassifier(
        n_estimators=model_config["n_estimators"],
        max_depth=model_config["max_depth"],
        learning_rate=model_config["learning_rate"],
        subsample=model_config["subsample"],
        colsample_bytree=model_config["colsample_bytree"],
        random_state=config["data"]["random_state"],
        eval_metric="logloss"
    )

	return model
