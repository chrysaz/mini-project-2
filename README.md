# AI Travel Planner

An intelligent travel planning assistant that creates personalized itineraries based on weather conditions, points of interest, and user preferences. The project uses LangChain, OpenAI's GPT model, and Streamlit to provide an interactive travel planning experience.

## Features

- **Natural Language Input**: Users can describe their travel plans in natural language
- **Weather Integration**: Automatically checks weather forecasts for the destination
- **Points of Interest**: Discovers local attractions using Wikipedia
- **Smart Scheduling**: Arranges indoor/outdoor activities based on weather
- **Interactive UI**: Clean Streamlit interface for easy interaction
- **Logging**: Comprehensive logging system for tracking operations

## Prerequisites

- Python 3.8+
- OpenAI API key
- OpenWeather API key
- Internet connection for API access

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd mini-project-2
```

2. Install dependencies using Poetry:
```bash
poetry install
```

3. Create a `.env` file in the project root with your API keys:
```env
OPENAI_MODEL_NAME=gpt-3.5-turbo
OPENAI_API_KEY=your_openai_api_key
OPENAI_ENDPOINT=https://api.openai.com/v1
WEATHER_API_KEY=your_openweather_api_key
```

## Usage

1. Start the Streamlit app:
```bash
poetry run streamlit run src/mini_project_2/project5.py
```

2. Enter your travel plans in natural language, for example:
   - "Plan a 3-day trip to Paris focusing on art and food"
   - "I want to visit London for 4 days and explore history and parks"

3. Click "Generate Itinerary" to receive your personalized travel plan

## Project Structure

```
mini-project-2/
├── src/
│   └── mini_project_2/
│       ├── __init__.py
│       └── project.py
├── tests/
│   ├── __init__.py
│   └── test_project.py
├── poetry.lock
├── pyproject.toml
└── README.md
```

## Features in Detail

### Weather Integration
- Uses OpenWeather API to fetch real-time weather forecasts
- Considers weather conditions for activity planning
- Adapts recommendations based on indoor/outdoor conditions

### Points of Interest Discovery
- Utilizes Wikipedia API to find local attractions
- Categorizes attractions by type (museums, parks, etc.)
- Filters and ranks based on relevance

### Smart Itinerary Generation
- Uses LangChain and GPT for intelligent planning
- Considers weather conditions when scheduling activities
- Balances different types of activities across days
- Provides detailed day-by-day recommendations

### State Management
- Uses Pydantic models for robust data validation
- Maintains consistent state throughout the planning process
- Handles errors and edge cases gracefully

## Testing

Run the tests using pytest:
```bash
poetry run pytest
```

The test suite includes:
- Weather node functionality tests
- Points of Interest (POI) node tests
- Planning node and itinerary generation tests

## Logging

The application maintains detailed logs in `logs/app.log`, tracking:
- API calls and responses
- User inputs and generated itineraries
- Errors and exceptions
- System state changes

## Error Handling

The system includes robust error handling for:
- Invalid user inputs
- API failures
- Missing environment variables
- Network connectivity issues


