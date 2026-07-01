import json

def save_output(data: dict, filename: str):
    file = json.dumps(data, indent=4)
    with open(f"/Users/hyosangkim/Desktop/repo/observatory-rag/.explore/output/{filename}.json", "w") as f:
        f.write(file)
