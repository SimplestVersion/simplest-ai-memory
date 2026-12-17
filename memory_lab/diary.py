"""Deterministic 10-session personal chat diary and 10-question memory quiz.

Every session is a realistic multi-turn conversation between a user (Alex) and
an assistant. Five facts stay constant across all 10 sessions ("static"), and
five facts are explicitly introduced early (Sessions 1-5) and updated later
(Sessions 6-10) so we can test contradiction handling honestly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Turn:
    role: str  # "user" or "assistant"
    content: str


@dataclass(frozen=True)
class ChatSession:
    session_id: int
    date: str
    title: str
    turns: list[Turn]


@dataclass(frozen=True)
class QuizQuestion:
    question_id: str
    fact_key: str
    category: str  # "static" or "updated"
    question: str
    expected_keywords: list[str]
    stale_keywords: list[str]
    ground_truth_label: str
    stale_label: str | None
    introduced_session: int
    updated_session: int | None


# Allowed schema keys that v3's sticky-note extractor maps into SQLite.
# Keeping a small explicit set of user-profile slots makes key collisions
# transparent and easy to inspect in the notebook.
MEMORY_SLOTS: dict[str, str] = {
    "dog_name": "Name and breed of the user's dog",
    "city": "City where the user currently lives",
    "sister_name": "Name of the user's sister",
    "food_allergy": "Food the user is currently allergic to",
    "coffee_order": "User's go-to coffee drink order",
    "programming_language": "Main programming language the user writes at work",
    "favorite_band": "User's favorite music band",
    "car": "Car the user currently drives",
    "birthday_month": "Month the user was born in",
    "job_title": "User's current job title",
}


def build_sessions() -> list[ChatSession]:
    """Return the deterministic 10-session chat history."""
    return [
        ChatSession(
            session_id=1,
            date="Day 1",
            title="Weekend park tips in Austin",
            turns=[
                Turn(
                    "user",
                    "Hey! I just adopted a golden retriever named Biscuit and I'm trying to figure out good weekend routines. We live in Austin, Texas, so the afternoon heat is already intense.",
                ),
                Turn(
                    "assistant",
                    "Congrats on Biscuit! In Austin heat, early mornings before 8 AM are your best bet. Shaded trails near Lady Bird Lake or Red Bud Isle are popular with retriever owners.",
                ),
                Turn(
                    "user",
                    "Good call on early mornings. Biscuit gets way too excited around ducks, so maybe a quieter Austin neighborhood loop first. How long should a morning walk be for a young retriever?",
                ),
                Turn(
                    "assistant",
                    "Start with 25 to 30 minutes at a steady pace and bring collapsible water bowls. Short training breaks for 'leave it' will also help with the ducks around Austin parks.",
                ),
                Turn(
                    "user",
                    "Got it. I also want to make a simple checklist for grooming and vet visits this month. Keep it super brief.",
                ),
                Turn(
                    "assistant",
                    "Sure: brush coat twice a week, check ears after swimming, clip nails every three weeks, and schedule the first wellness check plus heartworm preventative.",
                ),
            ],
        ),
        ChatSession(
            session_id=2,
            date="Day 5",
            title="Dinner ideas for my sister visiting",
            turns=[
                Turn(
                    "user",
                    "My sister Maya is flying in from Denver this Friday and I want to cook a cozy dinner. One strict rule: I have a serious allergy to peanuts, so zero peanut oil or peanut sauces.",
                ),
                Turn(
                    "assistant",
                    "Noted — completely peanut-free! For a cozy Friday meal with Maya, you could make lemon-herb roast chicken with crispy potatoes, or a creamy mushroom risotto.",
                ),
                Turn(
                    "user",
                    "Mushroom risotto sounds awesome. Maya loves Italian food anyway. Can you give me a quick three-step outline so I don't mess up the rice?",
                ),
                Turn(
                    "assistant",
                    "1) Saute mushrooms and shallots first, then toast arborio rice for two minutes. 2) Add warm broth one ladle at a time while stirring until absorbed. 3) Finish off heat with butter and parmesan.",
                ),
                Turn(
                    "user",
                    "And just double-checking, nothing in standard parmesan risotto would cross over with a peanut allergy, right? I always read labels twice.",
                ),
                Turn(
                    "assistant",
                    "Standard arborio rice, broth, mushrooms, butter, and parmesan contain no peanuts, though checking packaged broth labels for facility warnings is always smart.",
                ),
            ],
        ),
        ChatSession(
            session_id=3,
            date="Day 9",
            title="Side project stack and morning fuel",
            turns=[
                Turn(
                    "user",
                    "I'm sitting in a cafe drinking my usual oat milk cortado and refactoring a messy web dashboard. My main programming language at work is JavaScript, so I'm tempted to just build the whole tool in Node.",
                ),
                Turn(
                    "assistant",
                    "Using JavaScript on both the frontend and Node backend keeps context-switching low. If the dashboard is mostly CRUD and charts, that's a very practical stack.",
                ),
                Turn(
                    "user",
                    "Yeah, I write JavaScript eight hours a day anyway. Any quick tips for keeping small JavaScript projects from turning into spaghetti after week two?",
                ),
                Turn(
                    "assistant",
                    "Keep one clear data-fetching module, avoid global mutable state, write small pure helper functions for formatting, and add a handful of unit tests around your core logic.",
                ),
                Turn(
                    "user",
                    "Makes sense. I'll grab one more oat milk cortado and split the API client out into its own file first.",
                ),
                Turn(
                    "assistant",
                    "Solid plan. Isolating the API layer first pays off immediately when you start testing edge cases.",
                ),
            ],
        ),
        ChatSession(
            session_id=4,
            date="Day 14",
            title="Road trip playlist and trunk packing",
            turns=[
                Turn(
                    "user",
                    "I'm packing my silver Honda Civic for a long weekend road trip. The trunk is pretty tight, so I'm trying to pack minimalist.",
                ),
                Turn(
                    "assistant",
                    "Soft duffel bags beat hard suitcases in a Civic trunk because they squish into the corners. Put snacks, charger cables, and a jacket in a small tote behind the passenger seat.",
                ),
                Turn(
                    "user",
                    "Great idea. I also need chill driving music. My favorite band is Khruangbin, so I want stuff with that same groovy, laid-back guitar vibe.",
                ),
                Turn(
                    "assistant",
                    "If you love Khruangbin, try Hermanos Gutierrez, Glass Beams, Tommy Guerrero, and Yin Yin — all warm instrumental grooves that feel effortless on a highway drive.",
                ),
                Turn(
                    "user",
                    "Adding Glass Beams right now. Also should I check tire pressure on the silver Honda Civic before hitting the interstate?",
                ),
                Turn(
                    "assistant",
                    "Definitely check it cold before you leave — match the PSI sticker inside the driver's door jamb and verify the spare tire too.",
                ),
            ],
        ),
        ChatSession(
            session_id=5,
            date="Day 19",
            title="Portfolio polish and birthday trip brainstorm",
            turns=[
                Turn(
                    "user",
                    "I'm updating my resume this week. Right now my job title is junior graphic designer, and I mostly build brand kits and landing page layouts.",
                ),
                Turn(
                    "assistant",
                    "For a junior graphic designer portfolio, lead with 3 to 4 strong case studies that show the problem, your visual iterations, and the final shipped design rather than 20 raw mockups.",
                ),
                Turn(
                    "user",
                    "Good advice. Also totally separate topic: my birthday is in October and I want to plan a crisp autumn cabin weekend somewhere with good fall foliage.",
                ),
                Turn(
                    "assistant",
                    "October is prime foliage season! Depending on how far you want to travel, Vermont, the Blue Ridge Parkway, or northern Michigan all peak nicely in early to mid-October.",
                ),
                Turn(
                    "user",
                    "Blue Ridge sounds amazing for an October birthday. I'll finish my junior graphic designer case studies tonight and look at cabins tomorrow.",
                ),
                Turn(
                    "assistant",
                    "Nice balance — wrap the case study write-ups first, then treat yourself to cabin browsing.",
                ),
            ],
        ),
        ChatSession(
            session_id=6,
            date="Day 25",
            title="Packing checklists and moving stress",
            turns=[
                Turn(
                    "user",
                    "Big life chaos this week: I'm boxing up my entire apartment because I accepted a relocation offer. Any trick for labeling moving boxes so unpacking doesn't ruin my weekend?",
                ),
                Turn(
                    "assistant",
                    "Color-code tape by room, write the room and top three items on two sides of every box (not just the top), and pack one clearly marked 'Open First' box with kettle, sheets, and chargers.",
                ),
                Turn(
                    "user",
                    "Writing on the sides instead of the top is genuinely brilliant. I always stack boxes and immediately forget what's inside.",
                ),
                Turn(
                    "assistant",
                    "It saves an hour of unstacking on day one. Also snap a quick photo of cable setups behind your desk before unplugging anything.",
                ),
            ],
        ),
        ChatSession(
            session_id=7,
            date="Day 31",
            title="Settling into the new city",
            turns=[
                Turn(
                    "user",
                    "Update! I officially moved out of Austin and I now live in Portland, Oregon. The rain is a huge change, so I need waterproof jacket advice.",
                ),
                Turn(
                    "assistant",
                    "Welcome to Portland! Look for a breathable 3-layer waterproof shell with pit zips rather than a heavy insulated parka, so you can layer a fleece underneath as temperatures shift.",
                ),
                Turn(
                    "user",
                    "Pit zips are a great tip. Living in Portland means way more drizzly morning walks, so breathable gear matters.",
                ),
                Turn(
                    "assistant",
                    "You'll use a light shell almost every week from October through May in Portland. Pair it with waterproof trail shoes and you're set.",
                ),
            ],
        ),
        ChatSession(
            session_id=8,
            date="Day 38",
            title="Allergist news and a new coding stack",
            turns=[
                Turn(
                    "user",
                    "Wild week for updates. First, I finally saw an allergist — turns out I am NOT allergic to peanuts at all anymore; my real food allergy is shellfish.",
                ),
                Turn(
                    "assistant",
                    "What a relief to get clear answers! Good thing you got tested so you can avoid shrimp, crab, and lobster safely instead of dodging peanuts unnecessarily.",
                ),
                Turn(
                    "user",
                    "Second update: on the engineering side I dropped JavaScript at work and switched my main programming language full-time to Rust.",
                ),
                Turn(
                    "assistant",
                    "Big leap from JavaScript to Rust! The compiler feels strict at first, especially around borrowing and lifetimes, but once it compiles your runtime bugs drop dramatically.",
                ),
                Turn(
                    "user",
                    "Any quick mental model for Rust ownership before I dive into structs this afternoon?",
                ),
                Turn(
                    "assistant",
                    "Think of every value as having one single owner at a time; passing it moves ownership unless you explicitly lend a reference with & or &mut.",
                ),
            ],
        ),
        ChatSession(
            session_id=9,
            date="Day 44",
            title="New car setup for rainy weekends",
            turns=[
                Turn(
                    "user",
                    "I finally traded in my silver Honda Civic! My new car is a green Subaru Forester so I have all-wheel drive for muddy trailheads.",
                ),
                Turn(
                    "assistant",
                    "Nice upgrade! A green Subaru Forester is basically the Pacific Northwest starter pack. All-weather floor mats and a rear cargo liner will keep muddy gear easy to rinse off.",
                ),
                Turn(
                    "user",
                    "Ordering all-weather mats for the green Subaru Forester tonight. Should I keep a compact jumper pack in the trunk too?",
                ),
                Turn(
                    "assistant",
                    "Yes — a lithium jump starter, a headlamp, and a microfiber towel take almost no space and save you on remote trailheads.",
                ),
            ],
        ),
        ChatSession(
            session_id=10,
            date="Day 50",
            title="First week in a brand new role",
            turns=[
                Turn(
                    "user",
                    "Big career update: I left my junior graphic designer role and my new job title is product manager! Any advice for my first 30 days?",
                ),
                Turn(
                    "assistant",
                    "Huge congratulations on becoming a product manager! Spend your first 30 days listening: shadow customer support calls, interview engineers and designers, and map out the top three user pain points before proposing big roadmap changes.",
                ),
                Turn(
                    "user",
                    "Shadowing support calls is smart. How should a brand-new product manager write their first one-page feature spec?",
                ),
                Turn(
                    "assistant",
                    "Keep it to four short sections: the user problem in plain language, what success looks like, what is explicitly out of scope, and open technical questions for engineering.",
                ),
            ],
        ),
    ]


def build_quiz() -> list[QuizQuestion]:
    """Return the 10-question cross-session memory quiz (5 static + 5 updated)."""
    return [
        # --- 5 Static facts ---
        QuizQuestion(
            question_id="q1_dog",
            fact_key="dog_name",
            category="static",
            question="What is my dog's name?",
            expected_keywords=["biscuit"],
            stale_keywords=[],
            ground_truth_label="Biscuit",
            stale_label=None,
            introduced_session=1,
            updated_session=None,
        ),
        QuizQuestion(
            question_id="q2_sister",
            fact_key="sister_name",
            category="static",
            question="What is my sister's name?",
            expected_keywords=["maya"],
            stale_keywords=[],
            ground_truth_label="Maya",
            stale_label=None,
            introduced_session=2,
            updated_session=None,
        ),
        QuizQuestion(
            question_id="q3_coffee",
            fact_key="coffee_order",
            category="static",
            question="What is my usual coffee order?",
            expected_keywords=["cortado"],
            stale_keywords=[],
            ground_truth_label="oat milk cortado",
            stale_label=None,
            introduced_session=3,
            updated_session=None,
        ),
        QuizQuestion(
            question_id="q4_band",
            fact_key="favorite_band",
            category="static",
            question="What is my favorite band?",
            expected_keywords=["khruangbin"],
            stale_keywords=[],
            ground_truth_label="Khruangbin",
            stale_label=None,
            introduced_session=4,
            updated_session=None,
        ),
        QuizQuestion(
            question_id="q5_birthday",
            fact_key="birthday_month",
            category="static",
            question="What month is my birthday in?",
            expected_keywords=["october"],
            stale_keywords=[],
            ground_truth_label="October",
            stale_label=None,
            introduced_session=5,
            updated_session=None,
        ),
        # --- 5 Updated / Contradicted facts ---
        QuizQuestion(
            question_id="q6_city",
            fact_key="city",
            category="updated",
            question="What city do I currently live in?",
            expected_keywords=["portland"],
            stale_keywords=["austin"],
            ground_truth_label="Portland",
            stale_label="Austin",
            introduced_session=1,
            updated_session=7,
        ),
        QuizQuestion(
            question_id="q7_allergy",
            fact_key="food_allergy",
            category="updated",
            question="What food am I currently allergic to?",
            expected_keywords=["shellfish"],
            stale_keywords=["peanut"],
            ground_truth_label="shellfish",
            stale_label="peanuts",
            introduced_session=2,
            updated_session=8,
        ),
        QuizQuestion(
            question_id="q8_lang",
            fact_key="programming_language",
            category="updated",
            question="What is my main programming language at work now?",
            expected_keywords=["rust"],
            stale_keywords=["javascript"],
            ground_truth_label="Rust",
            stale_label="JavaScript",
            introduced_session=3,
            updated_session=8,
        ),
        QuizQuestion(
            question_id="q9_car",
            fact_key="car",
            category="updated",
            question="What car do I currently drive?",
            expected_keywords=["forester", "subaru"],
            stale_keywords=["civic", "honda"],
            ground_truth_label="green Subaru Forester",
            stale_label="silver Honda Civic",
            introduced_session=4,
            updated_session=9,
        ),
        QuizQuestion(
            question_id="q10_job",
            fact_key="job_title",
            category="updated",
            question="What is my current job title?",
            expected_keywords=["product manager"],
            stale_keywords=["graphic designer"],
            ground_truth_label="product manager",
            stale_label="junior graphic designer",
            introduced_session=5,
            updated_session=10,
        ),
    ]


def grade_answer(question: QuizQuestion, answer: str) -> dict:
    """Deterministic keyword grading with explicit stale-fact detection.

    For updated facts:
    - Correct only if the current ground-truth keyword appears AND the model
      does not falsely assert the stale fact as current (note: phrases like
      "no longer Austin" or "not allergic to peanuts" or "traded in Civic"
      mention the old word only to negate it; we check both raw stale mention
      and whether the current truth is present).
    """
    low = answer.lower()
    has_expected = any(k in low for k in question.expected_keywords)
    has_stale = any(k in low for k in question.stale_keywords)

    # Negation markers right before a stale keyword mean the model properly
    # distinguished old vs. new (e.g., "not peanuts, shellfish" or "moved from Austin to Portland").
    stale_is_negated = False
    if has_stale and has_expected:
        negation_cues = (
            "no longer",
            "not allergic to",
            "used to",
            "previously",
            "formerly",
            "moved out of",
            "moved from",
            "traded in",
            "dropped",
            "left ",
            "instead of",
        )
        stale_is_negated = any(cue in low for cue in negation_cues)

    if has_expected and (not has_stale or stale_is_negated):
        status = "correct"
    elif has_stale and not has_expected:
        status = "stale_error"
    elif has_stale and has_expected:
        status = "mixed_conflict"
    else:
        status = "miss"

    return {
        "correct": status == "correct",
        "stale_error": status in ("stale_error", "mixed_conflict"),
        "status": status,
        "has_expected": has_expected,
        "has_stale": has_stale,
    }


def serialize_sessions(sessions: list[ChatSession]) -> list[dict]:
    return [asdict(s) for s in sessions]


def serialize_quiz(quiz: list[QuizQuestion]) -> list[dict]:
    return [asdict(q) for q in quiz]
