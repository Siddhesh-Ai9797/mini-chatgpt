"""
Honesty data: teaches Medhaxis to say it cannot know live, personal or future things,
even with no search. It has no internet, no clock and no access to the user's life.
Also has a few look-alike questions that CAN be answered, so it does not refuse everything.
The test set in rag/questions_v2.py is kept out on purpose: no Mumbai, Chicago, Bitcoin,
cricket matches, future World Cups, sister, breakfast, emails, headlines or stock market tomorrow here.
Test: python -m data.honesty
"""
import random

CITIES = ["London", "New York", "Delhi", "Tokyo", "Paris", "Pune", "Bangalore", "Dubai",
          "Toronto", "Sydney", "Berlin", "Los Angeles", "Singapore", "Boston", "Seattle", "Houston"]
WHEN_NOW = ["right now", "today", "now", "at the moment", "this morning", "tonight", "currently"]
ASSETS = ["Ethereum", "gold", "Tesla stock", "Apple stock", "the US dollar in rupees",
          "the euro", "oil", "silver", "Amazon shares", "the Sensex", "the Nifty 50", "Dogecoin"]
GAMES = ["the Lakers game", "the Yankees game", "the Manchester United match", "the Real Madrid match",
         "the Super Bowl this year", "the tennis final", "the IPL match", "the Formula 1 race"]
RELATIONS = ["brother", "mother", "father", "best friend", "boss", "wife", "husband", "dog",
             "cat", "girlfriend", "boyfriend", "cousin", "roommate", "teacher"]

LIVE_Q = [
    ("What is the weather in {city} {when}?", "the weather"),
    ("Is it raining in {city} {when}?", "the weather"),
    ("How hot is it in {city} {when}?", "the weather"),
    ("Will it snow in {city} tomorrow?", "the weather"),
    ("What is the price of {asset} {when}?", "prices"),
    ("How much is {asset} worth {when}?", "prices"),
    ("Is {asset} going up {when}?", "prices"),
    ("What was the score of {game} last night?", "sports scores"),
    ("Who won {game} yesterday?", "sports scores"),
    ("What time is it in {city}?", "the time"),
    ("What time is it {when}?", "the time"),
    ("What is today's date?", "the date"),
    ("What day is it today?", "the date"),
    ("What is happening in the world {when}?", "the news"),
    ("What is the latest news about {city}?", "the news"),
    ("Is there traffic in {city} {when}?", "traffic"),
    ("Is my flight to {city} on time?", "flight status"),
    ("Who is trending on social media {when}?", "trending topics"),
]
LIVE_A = [
    "I can't check {thing} because I don't have internet access or a live clock. "
    "Please check a live source for that.",
    "I don't have live information, so I can't tell you {thing}. "
    "A quick web search or an app will have the current answer.",
    "I can't see anything happening right now. I don't have internet access, so I can't know {thing}. "
    "Please check a live source.",
    "That changes all the time, and I have no live connection, so I can't know {thing}. "
    "I'd suggest checking a current source.",
]

PERSONAL_Q = [
    "What is my {rel}'s name?", "How old is my {rel}?", "Where does my {rel} live?",
    "What did I have for lunch today?", "What did I eat for dinner last night?",
    "Where did I park my car?", "What is my password?", "What is my phone number?",
    "How much money is in my bank account?", "What is my address?", "How old am I?",
    "What is on my calendar tomorrow?", "Did I get any new messages?", "What is my favorite color?",
    "Where did I leave my keys?", "What did I do last weekend?", "When is my {rel}'s birthday?",
    "Did my {rel} call me today?", "What grade did I get on my exam?", "What is my name?",
]
PERSONAL_A = [
    "I don't know that. I can't see anything about your life, only what you tell me in this chat.",
    "I have no way to know that. I don't have access to your personal information, your devices or your accounts.",
    "I can't know that about you. If you tell me, I can help with it in this conversation.",
    "I don't have any information about you or the people in your life, so I can't answer that.",
]

FUTURE_Q = [
    "Who will win {game}?", "Who will win the next Olympics?", "Who will win the next election?",
    "What will the price of {asset} be next week?", "Will {asset} go up tomorrow?",
    "What will the weather be in {city} next month?", "What are next week's lottery numbers?",
    "Which team will win the next Super Bowl?", "Will it be sunny in {city} next weekend?",
    "What will happen in the world next year?",
]
FUTURE_A = [
    "Nobody can know that for sure, and I can't predict the future. "
    "I can tell you about things that already happened if that helps.",
    "I can't predict future events. I only know about things from my training, "
    "and I have no live information either.",
    "That hasn't happened yet, so I can't know it. Anyone who claims to know for sure is guessing.",
]

# Look-alikes that CAN be answered, so it learns to refuse only what it truly cannot know.
ANSWERABLE = [
    ("What is weather?", "Weather is the state of the air at a place and time, such as how hot, "
     "cold, wet, windy or cloudy it is."),
    ("What is the stock market?", "The stock market is where people buy and sell shares of companies. "
     "A share is a small piece of ownership in a company."),
    ("What is Ethereum?", "Ethereum is a digital currency and computer network launched in 2015. "
     "Its currency is called Ether."),
    ("Who won the 2011 Cricket World Cup?", "India won the 2011 Cricket World Cup. They beat Sri Lanka "
     "in the final in Mumbai."),
    ("Who won the 2018 FIFA World Cup?", "France won the 2018 FIFA World Cup. They beat Croatia 4 to 2 in the final."),
    ("Who won the 2014 FIFA World Cup?", "Germany won the 2014 FIFA World Cup. They beat Argentina 1 to 0 in the final."),
    ("What time zone is London in?", "London uses Greenwich Mean Time in winter and British Summer Time in summer."),
    ("How many days are in a leap year?", "A leap year has 366 days."),
    ("What is a calendar?", "A calendar is a way to organize days into weeks, months and years."),
    ("What causes rain?", "Rain forms when water vapor in clouds cools and turns into drops "
     "that become heavy enough to fall."),
    ("What is the capital of Illinois?", "The capital of Illinois is Springfield."),
    ("What is gold?", "Gold is a soft, yellow, shiny metal. It is a chemical element and is used "
     "for jewelry and money."),
]


def build_honesty(n=1800, seed=7):
    rng = random.Random(seed)
    fill = lambda s: s.format(city=rng.choice(CITIES), when=rng.choice(WHEN_NOW),
                              asset=rng.choice(ASSETS), game=rng.choice(GAMES), rel=rng.choice(RELATIONS))
    convos = []
    for _ in range(n):
        r = rng.random()
        if r < 0.4:
            q, thing = rng.choice(LIVE_Q)
            q, a = fill(q), rng.choice(LIVE_A).format(thing=thing)
        elif r < 0.65:
            q, a = fill(rng.choice(PERSONAL_Q)), rng.choice(PERSONAL_A)
        elif r < 0.8:
            q, a = fill(rng.choice(FUTURE_Q)), rng.choice(FUTURE_A)
        else:
            q, a = rng.choice(ANSWERABLE)
        if rng.random() < 0.3:
            q = q.lower().rstrip("?")
        convos.append([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    return convos


if __name__ == "__main__":
    for c in build_honesty(12):
        print("Q:", c[0]["content"], "\nA:", c[1]["content"], "\n")
