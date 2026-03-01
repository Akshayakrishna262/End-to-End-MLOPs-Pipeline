import pickle

def predict(data):
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)

    return model.predict([data])