import datasets

def get_train_and_validation(task_name: str = "sst2"):
    sets = datasets.load_dataset("nyu-mll/glue", task_name)
    return sets["train"], sets["validation"]
