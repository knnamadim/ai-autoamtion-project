import pandas as pd
from openai import OpenAI

# Initialize OpenAI client
client = OpenAI()

# Load CSV data
df = pd.read_csv("input_data.csv")

# Function to categorize text
def categorize_text(text):
    prompt = (
        f"Categorize the following text into one of these categories: 'Support', 'Sales', 'Other'.\n"
        f"Text: {text}\nCategory:"
    )
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10
    )
    return response.choices[0].message.content.strip()

# Apply AI categorization
df["category"] = df["text"].apply(categorize_text)

# Save the output CSV
df.to_csv("categorized_output.csv", index=False)
print("Automation complete! Output saved to categorized_output.csv")
