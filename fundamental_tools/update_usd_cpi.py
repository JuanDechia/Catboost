import sqlite3
def update_usd_cpi(date, time, value):
    conn = sqlite3.connect('C:/Users/angel/AppData/Roaming/MetaQuotes/Terminal/1640F6577B1C4EC659BF41EA9F6C38ED/MQL5/Files/MarketData.sqlite')
    cursor = conn.cursor()
    cursor.execute('''
    INSERT INTO usd_cpi (date, time, value)
    VALUES (?, ?, ?)
    ''', (date, time, value))
    conn.commit()
    conn.close()

# Example usage
update_usd_cpi('2024-04-10', '12:00', 3.50)
