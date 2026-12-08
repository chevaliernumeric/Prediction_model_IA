-- Separate database for automated tests: tests drop and recreate its tables,
-- so they must never touch the main database.
CREATE DATABASE prediction_test;
