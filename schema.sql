-- Optional MySQL logging for the university chatbot.
-- Only needed if you want chat logs saved. The app works without MySQL.
-- Run this in MySQL once, then set MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DB.

CREATE DATABASE IF NOT EXISTS university_bot;
USE university_bot;

CREATE TABLE IF NOT EXISTS chat_logs (
  id INT AUTO_INCREMENT PRIMARY KEY,
  tag VARCHAR(100),
  user_msg TEXT,
  bot_res TEXT,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
