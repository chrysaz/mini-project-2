from unittest.mock import patch, MagicMock
import pytest
from mini_project_2.project import TravelAgent, GraphState

@pytest.fixture
def mock_env():
    mock_env_vars = {
        "OPENAI_MODEL_NAME": "gpt-4-turbo",
        "OPENAI_API_KEY": "test-key",
        "OPENAI_ENDPOINT": "test-endpoint",
        "WEATHER_API_KEY": "test-weather-key"
    }
    with patch.dict('os.environ', mock_env_vars):
        yield

def test_weather_node(mock_env):
    """Test the weather node functionality"""
    agent = TravelAgent()
    
    with patch('mini_project_2.project5.get_weather_forecast') as mock_weather:
        # Mock weather forecast data
        mock_forecast = {
            "city": "London",
            "forecasts": [
                {
                    "date": "2025-10-01",
                    "weather": "Rain",
                    "description": "light rain",
                    "temperature_celsius": 18
                }
            ]
        }
        mock_weather.run.return_value = mock_forecast
        
        # Test state
        state = GraphState(city="London", days=1, interests=["museums"])
        result = agent.weather_node(state)
        
        # Assertions
        assert result.weather == mock_forecast
        assert len(result.weather["forecasts"]) == 1
        assert result.weather["forecasts"][0]["weather"] == "Rain"
        mock_weather.run.assert_called_once_with({"city": "London", "days": 1})

def test_poi_node(mock_env):
    """Test the POI (Points of Interest) node functionality"""
    agent = TravelAgent()
    
    with patch('mini_project_2.project5.find_points_of_interest') as mock_poi:
        # Mock POI data
        mock_poi.run.side_effect = [
            ["British Museum", "National Gallery"],  # museums
            ["Hyde Park", "Regent's Park"]          # parks
        ]
        
        # Test state
        state = GraphState(
            city="London",
            categories=["museums", "parks"]
        )
        
        result = agent.poi_node(state)
        
        # Assertions
        assert len(result.activities) == 2
        assert "museums" in result.activities
        assert "parks" in result.activities
        assert result.activities["museums"] == ["British Museum", "National Gallery"]
        assert result.activities["parks"] == ["Hyde Park", "Regent's Park"]
        assert mock_poi.run.call_count == 2

def test_plan_node(mock_env):
    """Test the plan node's itinerary generation"""
    agent = TravelAgent()
    
    # Create test state with weather and activities
    test_state = GraphState(
        city="Paris",
        days=2,
        weather={
            "forecasts": [
                {"date": "2025-10-01", "weather": "Clear", "description": "clear sky"},
                {"date": "2025-10-02", "weather": "Rain", "description": "light rain"}
            ]
        },
        activities={
            "museums": ["Louvre", "Musée d'Orsay"],
            "parks": ["Luxembourg Gardens", "Tuileries Garden"]
        }
    )
    
    # Mock LLM response
    agent.llm = MagicMock()
    expected_itinerary = """
    Day 1 (Clear): Visit the Luxembourg Gardens and Tuileries Garden
    Day 2 (Rain): Explore the Louvre and Musée d'Orsay
    """
    agent.llm.invoke.return_value = MagicMock(content=expected_itinerary)
    
    # Run the plan node
    result = agent.plan_node(test_state)
    
    # Assertions
    assert result.itinerary == expected_itinerary.strip()
    assert agent.llm.invoke.call_count == 1
    # Verify the prompt includes weather and activities
    prompt_arg = agent.llm.invoke.call_args[0][0]
    assert "Clear" in prompt_arg
    assert "Rain" in prompt_arg
    assert "Louvre" in prompt_arg
    assert "Luxembourg Gardens" in prompt_arg