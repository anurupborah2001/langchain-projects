##ProxyUrl is a  linkedin scraper tool for profile information
import os, requests

try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

##Github list contiang json for linked profile: https://gist.github.com/emarco177/0d6a3f93dd06634d95e46a2782ed7490
# Course repo: https://github.com/emarco177/ice_breaker


def scrape_linkedin_profile(linkedin_profile_url: str, mock: bool = False):
    """
    We will use Scrapin Io to scrapre the linkedIn data
    Manually scrape information for LinkedIn profile
    """
    if mock:
        linkedin_profile_url = "https://gist.githubusercontent.com/emarco177/859ec7d786b45d8e3e3f688c6c9139d8/raw/5eaf8e46dc29a98612c8fe0c774123a7a2ac4575/eden-marco-scrapin.json"
        response = requests.get(linkedin_profile_url, timeout=10)
    else:
        api_endpoint = "https://nubela.co/proxycurl/api/v2/linkedin"
        headers = {"Authorization": f"Bearer {os.environ["PROXYCURL_API_KEY"]}"}
        params = {
            "url": linkedin_profile_url,
        }
        response = requests.get(
            api_endpoint, params=params, headers=headers, timeout=10
        )
    data = response.json()
    data = {
        k: v
        for k, v in data.items()
        if v not in ([], "", None) and k not in ["certifications"]
    }
    if data.get("groups"):
        for group_dict in data.get("groups"):
            group_dict.pop("profile_pic_url")

    return data


if __name__ == "__main__":
    print(scrape_linkedin_profile("https://linkedin.com/in/anurup-borah-134b0232"))
