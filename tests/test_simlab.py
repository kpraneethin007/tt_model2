import json
from simlab.generate import generate
def test_generator(tmp_path):
    assert generate(tmp_path,2,5,60,7)==6
    labels=json.loads((tmp_path/"labels.json").read_text())["labels"]
    assert len(labels)==6
    assert all(not labels[f"0:{i}"]["visible"] for i in range(2,5))
