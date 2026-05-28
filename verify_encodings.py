import pickle

with open("trainer/face_encodings.pickle", "rb") as f:
    d = pickle.load(f)

names = d["names"]
encs  = d["encodings"]
print(f"Total encodings : {len(encs)}")
print(f"Unique persons  : {sorted(set(names))}")
