import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


def _get_config_value(name):
    """Read a setting from environment variables or Streamlit Cloud secrets.

    Environment variables take precedence so local .env development continues
    to work. Streamlit secrets are used as a fallback when deployed to Streamlit
    Community Cloud.
    """
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st

        return st.secrets.get(name)
    except Exception:
        # Streamlit may not be available or configured outside the hosted app.
        return None


NEO4J_URI = _get_config_value("NEO4J_URI")
NEO4J_USERNAME = _get_config_value("NEO4J_USERNAME")
NEO4J_PASSWORD = _get_config_value("NEO4J_PASSWORD")


def get_driver():
    """Create and verify a Neo4j connection."""

    if not all([NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
        raise ValueError(
            "Neo4j credentials are missing. Add NEO4J_URI, "
            "NEO4J_USERNAME, and NEO4J_PASSWORD to your .env file "
            "or Streamlit Cloud secrets."
        )

    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
    )

    try:
        driver.verify_connectivity()
        return driver
    except Exception:
        driver.close()
        raise


def recommend_careers(resume_skills):
    """Compare resume skills against career requirements."""

    skills = [
        skill.strip().lower()
        for skill in resume_skills
        if isinstance(skill, str) and skill.strip()
    ]

    query = """
    MATCH (c:Career)-[:REQUIRES]->(s:Skill)

    WITH c,
         collect(s.name) AS requiredSkills,
         $resumeSkills AS candidateSkills

    WITH c, requiredSkills, candidateSkills,
         [skill IN requiredSkills
          WHERE toLower(skill) IN candidateSkills]
          AS matchedSkills

    RETURN
        c.name AS career,
        matchedSkills,
        [skill IN requiredSkills
         WHERE NOT toLower(skill) IN candidateSkills]
          AS missingSkills,
        size(matchedSkills) AS matchedCount,
        size(requiredSkills) AS requiredCount,
        round(
            100.0 * size(matchedSkills) /
            size(requiredSkills)
        ) AS coveragePercent

    ORDER BY coveragePercent DESC, career ASC
    """

    driver = get_driver()

    try:
        with driver.session() as session:
            result = session.run(
                query,
                resumeSkills=skills
            )
            return [record.data() for record in result]
    finally:
        driver.close()


if __name__ == "__main__":
    print("Testing Neo4j connection...")

    try:
        driver = get_driver()
        driver.close()

        print("SUCCESS: Connected to Neo4j Aura!")

        test_skills = ["Python", "SQL", "Git"]
        recommendations = recommend_careers(test_skills)

        print("\nCareer recommendations:")

        for career in recommendations:
            print(f"\nCareer: {career['career']}")
            print(f"Coverage: {career['coveragePercent']}%")
            print(f"Matched skills: {career['matchedSkills']}")
            print(f"Missing skills: {career['missingSkills']}")

    except Exception as error:
        print(f"ERROR: {error}")


def get_career_graph():
    """Fetch career nodes, skill nodes, and their relationships."""

    query = """
    MATCH (c:Career)-[:REQUIRES]->(s:Skill)
    RETURN c.name AS career, collect(s.name) AS skills
    ORDER BY career
    """

    driver = get_driver()

    try:
        with driver.session() as session:
            result = session.run(query)
            return [record.data() for record in result]
    finally:
        driver.close()
