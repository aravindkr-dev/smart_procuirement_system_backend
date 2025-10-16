import requests

API_KEY = '6eeaf999d64dd3974348d24691a67f2e'  # Replace with your actual API key
BASE = 'INR'
CURRENCIES = 'XAG'  # Use XCU for copper. Check documentation or supported symbols endpoint for steel.

url = f"https://api.metalpriceapi.com/v1/latest?api_key={API_KEY}&base={BASE}&currencies={CURRENCIES}"

response = requests.get(url)
data = response.json()

if data['success']:
    print("Latest Metal Prices in INR:")
    for metal, rate in data['rates'].items():
        print(f"{metal}: {rate}")
else:
    print("Error fetching data:", data.get('error', 'Unknown error'))
