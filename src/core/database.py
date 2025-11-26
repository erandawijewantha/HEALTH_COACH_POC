# data_ingestion.py
# Loads Kaggle Sleep Health and Lifestyle Dataset into SQLite database

import pandas as pd
import sqlite3
import os
from src.utils.helpers import logger

def create_database():
    """
    Create SQLite database and table for user health logs.
    Table schema matches the Kaggle dataset structure.
    """
    db_path = "data/health_data.db"
    
    try:
        # Create data directory if it doesn't exist
        os.makedirs("data", exist_ok=True)
        
        # Connect to database (creates file if doesn't exist)
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Create table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER,
                gender TEXT,
                age INTEGER,
                occupation TEXT,
                sleep_duration REAL,
                quality_of_sleep INTEGER,
                physical_activity_level INTEGER,
                stress_level INTEGER,
                bmi_category TEXT,
                blood_pressure TEXT,
                heart_rate INTEGER,
                daily_steps INTEGER,
                sleep_disorder TEXT
            )
        """)
        
        conn.commit()
        logger.info(f"Database created/verified at {db_path}")
        
        return conn
    
    except Exception as e:
        logger.error(f"Error creating database: {str(e)}")
        raise

def load_csv_to_db(csv_path: str = "data/sleep_health.csv"):
    """
    Load CSV data into SQLite database.
    Cleans and transforms data as needed.
    
    Args:
        csv_path: path to the Kaggle CSV file
    """
    try:
        # Check if CSV exists
        if not os.path.exists(csv_path):
            logger.warning(f"CSV file not found at {csv_path}")
            logger.warning("Please download from: https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset")
            logger.warning(f"Save as: {csv_path}")
            return False
        
        logger.info(f"Loading CSV from {csv_path}")
        
        # Read CSV
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(df)} rows from CSV")
        
        # Clean column names (remove spaces, make lowercase)
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
        
        # Rename columns to match our schema if needed
        column_mapping = {
            'person_id': 'person_id',
            'gender': 'gender',
            'age': 'age',
            'occupation': 'occupation',
            'sleep_duration': 'sleep_duration',
            'quality_of_sleep': 'quality_of_sleep',
            'physical_activity_level': 'physical_activity_level',
            'stress_level': 'stress_level',
            'bmi_category': 'bmi_category',
            'blood_pressure': 'blood_pressure',
            'heart_rate': 'heart_rate',
            'daily_steps': 'daily_steps',
            'sleep_disorder': 'sleep_disorder'
        }
        
        # Keep only columns we need
        available_columns = [col for col in column_mapping.keys() if col in df.columns]
        df = df[available_columns]
        
        # Handle missing values
        df = df.fillna({
            'sleep_disorder': 'None',
            'bmi_category': 'Normal',
            'stress_level': 5
        })
        
        logger.info(f"Data cleaned. Shape: {df.shape}")
        
        # Create database connection
        conn = create_database()
        
        # Clear existing data
        cursor = conn.cursor()
        cursor.execute("DELETE FROM user_logs")
        conn.commit()
        logger.info("Cleared existing data from user_logs table")
        
        # Insert data
        df.to_sql('user_logs', conn, if_exists='append', index=False)
        logger.info(f"Inserted {len(df)} rows into user_logs table")
        
        # Verify insertion
        cursor.execute("SELECT COUNT(*) FROM user_logs")
        count = cursor.fetchone()[0]
        logger.info(f"Verified: {count} rows in database")
        
        conn.close()
        
        return True
    
    except Exception as e:
        logger.error(f"Error loading CSV to database: {str(e)}")
        raise

def get_user_data(person_id: int = None, limit: int = 10):
    """
    Retrieve user data from database.
    
    Args:
        person_id: specific person ID to retrieve (optional)
        limit: maximum number of rows to return
    
    Returns:
        pandas DataFrame with user data
    """
    try:
        db_path = "data/health_data.db"
        
        if not os.path.exists(db_path):
            logger.error("Database not found. Run data ingestion first.")
            return None
        
        conn = sqlite3.connect(db_path)
        
        if person_id is not None:
            query = f"SELECT * FROM user_logs WHERE person_id = {person_id}"
        else:
            query = f"SELECT * FROM user_logs LIMIT {limit}"
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        logger.info(f"Retrieved {len(df)} rows from database")
        return df
    
    except Exception as e:
        logger.error(f"Error retrieving user data: {str(e)}")
        return None

def get_user_profile(person_id: int):
    """
    Get complete user profile as dictionary.
    
    Args:
        person_id: person ID to retrieve
    
    Returns:
        dictionary with user profile data
    """
    try:
        df = get_user_data(person_id=person_id)
        
        if df is None or len(df) == 0:
            logger.warning(f"No data found for person_id {person_id}")
            return None
        
        # Convert first row to dictionary
        profile = df.iloc[0].to_dict()
        logger.info(f"Retrieved profile for person_id {person_id}")
        
        return profile
    
    except Exception as e:
        logger.error(f"Error getting user profile: {str(e)}")
        return None

def get_all_person_ids():
    """
    Get list of all person IDs in database.
    
    Returns:
        list of person IDs
    """
    try:
        db_path = "data/health_data.db"
        
        if not os.path.exists(db_path):
            logger.error("Database not found.")
            return []
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT DISTINCT person_id FROM user_logs ORDER BY person_id")
        person_ids = [row[0] for row in cursor.fetchall()]
        
        conn.close()
        logger.info(f"Found {len(person_ids)} unique person IDs")
        
        return person_ids
    
    except Exception as e:
        logger.error(f"Error getting person IDs: {str(e)}")
        return []

def main():
    """
    Main function to run data ingestion.
    Run this once to load the Kaggle dataset into SQLite.
    """
    try:
        logger.info("Starting data ingestion...")
        
        # Load CSV to database
        success = load_csv_to_db()
        
        if success:
            logger.info("Data ingestion completed successfully!")
            
            # Show sample data
            sample_df = get_user_data(limit=5)
            if sample_df is not None:
                logger.info("\nSample data:")
                print(sample_df.head())
        else:
            logger.warning("Data ingestion incomplete. Please check the CSV file.")
    
    except Exception as e:
        logger.error(f"Error during data ingestion: {str(e)}")
        raise

if __name__ == "__main__":
    main()