import sqlite3

DATABASE = "waste_history.db"


# -------------------------------------------------
# Create Database
# -------------------------------------------------

def create_database():

    connection = sqlite3.connect(DATABASE)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS classifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            confidence REAL NOT NULL,
            bin TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


# -------------------------------------------------
# Save Classification
# -------------------------------------------------

def save_classification(category, confidence, bin_name):

    connection = sqlite3.connect(DATABASE)

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO classifications
        (category, confidence, bin)
        VALUES (?, ?, ?)
    """, (
        category,
        confidence,
        bin_name
    ))

    connection.commit()
    connection.close()


# -------------------------------------------------
# Get Classification History
# -------------------------------------------------

def get_history():

    connection = sqlite3.connect(DATABASE)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT category, confidence, bin, timestamp
        FROM classifications
        ORDER BY id DESC
    """)

    history = cursor.fetchall()

    connection.close()

    return history


# -------------------------------------------------
# Get Dashboard Statistics
# -------------------------------------------------

def get_statistics():

    connection = sqlite3.connect(DATABASE)

    cursor = connection.cursor()

    # Total classifications
    cursor.execute("""
        SELECT COUNT(*)
        FROM classifications
    """)

    total = cursor.fetchone()[0]

    # Recyclable classifications
    cursor.execute("""
        SELECT COUNT(*)
        FROM classifications
        WHERE category IN (
            'Paper',
            'Plastic',
            'Cardboard',
            'Glass',
            'Metal'
        )
    """)

    recyclable = cursor.fetchone()[0]

    # Recyclable percentage
    if total > 0:
        recyclable_percentage = round(
            (recyclable / total) * 100
        )
    else:
        recyclable_percentage = 0

    # Number of different categories detected
    cursor.execute("""
        SELECT COUNT(DISTINCT category)
        FROM classifications
    """)

    categories = cursor.fetchone()[0]

    # Trash classifications
    cursor.execute("""
        SELECT COUNT(*)
        FROM classifications
        WHERE category = 'Trash'
    """)

    trash_count = cursor.fetchone()[0]

    # Simulated attention logic
    if total > 0 and trash_count / total >= 0.20:
        bins_attention = 1
    else:
        bins_attention = 0

    connection.close()

    return {
        "total": total,
        "recyclable": recyclable_percentage,
        "categories": categories,
        "attention": bins_attention
    }


# -------------------------------------------------
# Get Waste Distribution
# -------------------------------------------------

def get_distribution():
    conn = sqlite3.connect("waste_history.db")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT LOWER(category), COUNT(*)
        FROM classifications
        GROUP BY LOWER(category)
        ORDER BY COUNT(*) DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    total = sum(row[1] for row in rows)

    distribution = []

    for category, count in rows:
        percentage = round((count / total) * 100)

        distribution.append({
            "category": category.title(),
            "percentage": percentage
        })

    return distribution