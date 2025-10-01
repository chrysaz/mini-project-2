import os
import logging
import requests
import wikipedia
from pydantic import BaseModel
from typing import List, Dict, Optional
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import streamlit as st

os.makedirs("logs", exist_ok=True)
logging.basicConfig(filename="logs/app.log", filemode="a", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

load_dotenv()
logging.info("Environment variables loaded successfully.")

# Graph State Model
class GraphState(BaseModel):
    city: Optional[str] = None
    days: Optional[int] = None
    interests: List[str] = []
    weather: Optional[Dict] = None          # from weather API
    categories: List[str] = []              # from LLM
    activities: Dict[str, List[str]] = {}   # from Wikipedia
    itinerary: Optional[str] = None         # final output


# Tools
@tool
def get_weather_forecast(city: str, days: int) -> dict:
    """
    Get weather forecast for a given city and number of days using OpenWeatherMap.
    """
    logging.info(f"Fetching weather forecast for city={city}, days={days}")
    OPENWEATHER_API_KEY = os.getenv("WEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/forecast?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"

    try:
        res = requests.get(url)
        res.raise_for_status()
        data = res.json()

        forecasts = []
        seen_dates = set()
        for item in data["list"]:
            date = item["dt_txt"].split(" ")[0]
            if date not in seen_dates:
                seen_dates.add(date)
                forecasts.append({
                    "date": date,
                    "weather": item["weather"][0]["main"],
                    "description": item["weather"][0]["description"],
                    "temperature_celsius": item["main"]["temp"]
                })
            if len(forecasts) >= days:
                break

        logging.info(f"Weather data retrieved successfully: {len(forecasts)} days found.")
        return {"city": city, "forecasts": forecasts}
    except Exception as e:
        logging.error(f"Error fetching weather data: {e}")
        return {"error": str(e)}


@tool
def find_points_of_interest(city: str, category: str) -> List[str]:
    """
    Find POIs in a given city and category using Wikipedia search.
    """
    logging.info(f"Searching Wikipedia for POIs in {city} under category '{category}'")
    try:
        query = f"List of {category} in {city}"
        results = wikipedia.search(query, results=5)
        logging.info(f"Found {len(results)} POIs for category '{category}'.")
        return results or [f"No {category} found"]
    except Exception as e:
        logging.error(f"Error fetching POIs: {e}")
        return [f"Error: {e}"]

# Input Parsing
def parse_user_input(user_text: str, llm) -> Dict:
    """
    Use the LLM to extract structured fields from natural language user input.
    """
    logging.info(f"Parsing user input: {user_text}")
    prompt = f"""
    You are a strict parser.
    The user said: "{user_text}"
    Extract and return ONLY a valid Python dictionary with the following keys:
    {{
        "city": <string>,
        "days": <integer>,
        "interests": <list of lowercase strings>
    }}
    Example:
    Input: "Plan a 3-day trip to Paris about art and food"
    Output: {{ "city": "Paris", "days": 3, "interests": ["art", "food"] }}
    Do NOT include explanations or extra text.
    """

    response = llm.invoke(prompt)
    raw = response.content.strip()

    try:
        parsed = eval(raw)
        parsed["interests"] = [str(i).lower() for i in parsed.get("interests", [])]
        logging.info(f"Parsed input successfully: {parsed}")
        return parsed
    except Exception as e:
        logging.error(f"Failed to parse user input: {e}. Raw response: {raw}")
        return {"city": None, "days": None, "interests": []}


# TravelAgent Class
class TravelAgent:
    """
    An AI travel planner that:
    - fetches weather data
    - selects POI categories via LLM
    - gathers activities from Wikipedia
    - synthesizes an itinerary using the LLM
    """

    def __init__(self):
        logging.info("Initializing TravelAgent...")
        self.llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL_NAME"),
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_ENDPOINT"),
            temperature=0
        )
        self.graph = self._build_graph()
        logging.info("TravelAgent initialized successfully.")

    # Nodes
    def entry_node(self, state: GraphState) -> GraphState:
        logging.info(f"Entry node: city={state.city}, days={state.days}, interests={state.interests}")
        return state

    def weather_node(self, state: GraphState) -> GraphState:
        logging.info("Entering weather node...")
        forecast = get_weather_forecast.run({"city": state.city, "days": state.days})
        logging.info(f"Weather data fetched for {state.city}.")
        state.weather = forecast
        return state

    def category_selector_node(self, state: GraphState) -> GraphState:
        logging.info("Entering category selector node...")
        interests = ", ".join(state.interests)
        prompt = f"""
        You are a travel assistant.
        The user is traveling to {state.city} and is interested in {interests}.
        Suggest 1-2 categories of places they might want to visit for each interest, such as museums, parks, restaurants, beaches, markets, historical sites based on their interests.
        Return ONLY a Python list, like:
        ["museums", "restaurants", "parks"]
        and NOTHING else.
        """
        response = self.llm.invoke(prompt)
        raw = response.content.strip()
        logging.info(f"LLM response for categories: {raw}")
        try:
            categories = eval(raw)
            if not isinstance(categories, list):
                categories = [str(raw)]
        except Exception:
            categories = [interests]

        state.categories = categories
        logging.info(f"Categories selected: {categories}")
        return state

    def poi_node(self, state: GraphState) -> GraphState:
        logging.info("Entering POI node...")
        activities = {}
        for cat in state.categories:
            logging.info(f"Fetching POIs for category: {cat}")
            pois = find_points_of_interest.run({"city": state.city, "category": cat})
            activities[cat] = pois
        state.activities = activities
        logging.info("POI fetching complete.")
        return state

    def plan_node(self, state: GraphState) -> GraphState:
        logging.info("Entering plan node...")
        forecast_summary = "\n".join([
            f"{f['date']}: {f['weather']} ({f['description']})"
            for f in state.weather.get("forecasts", [])
        ])
        activities_text = "\n".join([
            f"{cat}: {', '.join(pois)}"
            for cat, pois in state.activities.items()
        ])

        prompt = f"""
        You are a professional travel planner.
        Destination: {state.city}
        Duration: {state.days} days

        Weather forecast:
        {forecast_summary}

        Available activities:
        {activities_text}

        Task:
        - Build a {state.days}-day itinerary.
        - State the temperature each day.
        - On sunny or clear days, choose outdoor activities.
        - On rainy days, choose indoor ones.
        - Be concise and friendly.
        """

        response = self.llm.invoke(prompt)
        state.itinerary = response.content.strip()
        logging.info("Itinerary generated successfully.")
        return state

    # Build Graph
    def _build_graph(self):
        logging.info("Building graph...")
        graph = StateGraph(GraphState)
        graph.add_node("entry", self.entry_node)
        graph.add_node("get_weather", self.weather_node)
        graph.add_node("select_categories", self.category_selector_node)
        graph.add_node("get_pois", self.poi_node)
        graph.add_node("generate_plan", self.plan_node)

        graph.set_entry_point("entry")
        graph.add_edge("entry", "get_weather")
        graph.add_edge("get_weather", "select_categories")
        graph.add_edge("select_categories", "get_pois")
        graph.add_edge("get_pois", "generate_plan")
        graph.add_edge("generate_plan", END)
        compiled_graph = graph.compile()
        logging.info("Graph built successfully.")
        return compiled_graph

    def run(self, city: str, days: int, interests: List[str]):
        logging.info(f"Running TravelAgent for city={city}, days={days}, interests={interests}")
        initial_state = GraphState(city=city, days=days, interests=interests)
        result = self.graph.invoke(initial_state)
        logging.info("TravelAgent run completed.")
        return result["itinerary"]

# Streamlit UI
st.title("AI Travel Planner")

st.markdown("""
Describe your desired trip, and let the Travel Planner plan your itinerary for you  
*(e.g. "Plan a 4-day trip to Paris about history and food")*
""")

user_text = st.text_area("Your trip description:", height=100)

if st.button("Generate Itinerary"):
    logging.info("User clicked 'Generate Itinerary'.")
    agent = TravelAgent()

    if user_text.strip():
        parsed = parse_user_input(user_text, agent.llm)
        city = parsed.get("city")
        days = parsed.get("days")
        interests = parsed.get("interests")
        logging.info(f"Parsed user input: city={city}, days={days}, interests={interests}")
    else:
        city = None
        days = None
        interests = None

    if not city or not days:
        st.warning("Please provide both a city and number of days.")
        logging.warning("Incomplete user input; missing city or days.")
    else:
        with st.spinner("Planning your trip..."):
            itinerary = agent.run(city, days, interests)
        st.success("Itinerary ready!")
        st.markdown("### Your AI-generated itinerary:")
        st.write(itinerary)
        logging.info("Itinerary displayed successfully.")
