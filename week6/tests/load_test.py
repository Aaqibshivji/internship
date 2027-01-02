import asyncio
import os
import time

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()
person = {
    "age": 39, "education-num": 13, "capital-gain": 2174, "capital-loss": 0,
    "hours-per-week": 40, "workclass": "State-gov",
    "marital-status": "Never-married", "occupation": "Adm-clerical",
    "relationship": "Not-in-family", "race": "White", "sex": "Male",
    "native-country": "United-States",
}


async def main():
    limit = asyncio.Semaphore(100)
    headers = {"x-api-key": os.environ["API_KEY"]}

    async with httpx.AsyncClient(timeout=60) as client:
        async def send():
            async with limit:
                start = time.perf_counter()
                try:
                    response = await client.post(
                        "http://127.0.0.1:8000/predict",
                        json=person, headers=headers)
                    ok = response.status_code == 200
                except httpx.HTTPError:
                    ok = False
                return ok, (time.perf_counter() - start) * 1000

        results = await asyncio.gather(*[send() for _ in range(1000)])

    times = [t for _, t in results]
    errors = sum(not ok for ok, _ in results)
    print(f"Requests: 1000, concurrency: 100, errors: {errors}")
    for p in (50, 95, 99):
        print(f"p{p}: {np.percentile(times, p):.1f} ms")


asyncio.run(main())