import sqlite3
def update_gbp_interest_rates(date, time, value):
    conn = sqlite3.connect('C:/Users/angel/AppData/Roaming/MetaQuotes/Terminal/1640F6577B1C4EC659BF41EA9F6C38ED/MQL5/Files/MarketData.sqlite')
    cursor = conn.cursor()
    cursor.execute('''
    INSERT INTO gbp_interest_rates (date, time, value)
    VALUES (?, ?, ?)
    ''', (date, time, value))
    conn.commit()
    conn.close()

# Example usage
update_gbp_interest_rates('2024-03-20', '12:00', 5.50)
