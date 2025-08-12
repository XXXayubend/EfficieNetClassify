import numpy as np
import json

black_image = [0] * (224 * 224 * 3)

white_image = [255] * (224 * 224 * 3)

random_image = np.random.randint(0, 256, 224*224*3).tolist()

with open('test_image.json', 'w') as f:
    json.dump({
        "black_image": {"data": black_image},
        "white_image": {"data": white_image},
        "random_image": {"data": random_image}
    }, f)