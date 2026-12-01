import os

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

package_dir = Path.home() / "eflux_ws/src/eflux_ros2"

load_dotenv(package_dir / ".env")

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

model = os.getenv("GEMINI_MODEL")

response = client.models.generate_content(
    model=model,

    contents=(
        "A robot requires a passage width of 0.34 m. "
        "A corridor is 0.45 m wide. "
        "Determine whether the robot can pass. "
        "Return your answer as JSON."
    ),

    config=types.GenerateContentConfig(
        response_mime_type="application/json"
    )
)

print(response.text)
