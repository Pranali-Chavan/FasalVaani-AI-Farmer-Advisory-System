from api.mandi_service import get_mandi_prices

try:
    prices = get_mandi_prices(
        commodity="tomato",
        state="maharashtra",
        limit=10,
    )

    if not prices:
        print("No tomato price records were returned.")

    for item in prices:
        print(item)

except Exception as error:
    print("Market price error:", error)