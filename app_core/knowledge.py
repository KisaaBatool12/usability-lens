"""Usability framework: label definitions (ISO 9126, ISO 25010, FURPS+) and the recommendation knowledge base.

Definitions, standards and cues are overridden at run time by `data/label_definitions.csv` from the bundle (the
"Label Definitions" sheet of the labelled dataset), so the app always shows the thesis wording. The recommended
actions are design guidance written for this app from established usability practice (ISO 9241-110 dialogue
principles and Nielsen's heuristics); they are not produced by the trained models.
"""

# Themes group the 13 usability labels for colour coding only (at most 6 colours on screen).
THEMES = {
    "Ease of use": {"color": "#257de0", "tint": "#e6f0fc"},
    "Findability & flow": {"color": "#f47230", "tint": "#fdeee6"},
    "Feedback & safety": {"color": "#00a383", "tint": "#e0f5f0"},
    "Inclusion & standards": {"color": "#6a4ce2", "tint": "#edeafc"},
    "Look & feel": {"color": "#d9418a", "tint": "#fbe9f2"},
    "No usability issue": {"color": "#6b7280", "tint": "#f1f2f4"},
}

LABELS = {
    "Operability": {
        "theme": "Ease of use", "severity": 3, "icon": ":material/touch_app:",
        "standards": "ISO 9126 / ISO 25010 Operability",
        "definition": "How easy the app is to operate and control.",
        "cues": "Easy to use, user friendly, clunky, too many steps, missing controls",
        "impact": "Everyday tasks take more taps, more time or more effort than users expect.",
        "actions": [
            "Map the 3–5 most frequent tasks and remove every step that does not need a decision from the user.",
            "Make touch targets at least 48 × 48 dp and keep primary actions within thumb reach.",
            "Offer shortcuts for repeat tasks: recent items, defaults remembered from last time, one-tap repeat.",
            "Replace free typing with pickers, autofill and sensible defaults wherever the input is predictable.",
        ],
        "keep": "Users find the app easy to operate. Protect the short task flows when adding features.",
        "metric": "Task completion time and number of taps for the top tasks.",
        "heuristic": "Flexibility and efficiency of use",
    },
    "Learnability & Training Time": {
        "theme": "Ease of use", "severity": 2, "icon": ":material/school:",
        "standards": "ISO 9126 / ISO 25010 Learnability; FURPS+ training time",
        "definition": "Effort and time needed to learn to use the app.",
        "cues": "Learning curve, onboarding, tutorials, beginner setup",
        "impact": "New users give up before they reach the value of the app.",
        "actions": [
            "Add a short, skippable onboarding that teaches by doing one real task, not by showing slides.",
            "Use progressive disclosure: show basic options first and reveal advanced ones when needed.",
            "Add contextual tips the first time a feature is opened, and let users replay them from Help.",
            "Test with first-time users and fix the steps where they hesitate or ask for help.",
        ],
        "keep": "Users find the app quick to learn. Keep onboarding short as the product grows.",
        "metric": "Time for a first-time user to finish a core task without help.",
        "heuristic": "Recognition rather than recall; Help and documentation",
    },
    "Understandability": {
        "theme": "Ease of use", "severity": 2.5, "icon": ":material/psychology:",
        "standards": "ISO 9126 Understandability; FURPS+ usability",
        "definition": "How easily users understand the app, its concepts and how to use it.",
        "cues": "Intuitive / confusing UI, unclear workflow, overly complicated",
        "impact": "Users misread screens or workflows and make wrong choices or leave.",
        "actions": [
            "Reduce visual clutter: fewer options per screen, a clear visual hierarchy and one primary action.",
            "Use plain words the users use (no internal jargon) in labels, menus and messages.",
            "Group related controls and explain unfamiliar concepts with a one-line hint next to them.",
            "Run a 5-user think-aloud test on the screens named in complaints and simplify what confuses them.",
        ],
        "keep": "Users find the app intuitive. Keep the language and layout simple when adding features.",
        "metric": "Share of users who can explain what a screen does after a 5-second look.",
        "heuristic": "Match between system and the real world; Aesthetic and minimalist design",
    },
    "Recognizability": {
        "theme": "Findability & flow", "severity": 2.5, "icon": ":material/search:",
        "standards": "ISO 25010 Appropriateness Recognizability",
        "definition": "Whether users can recognise that the app fits their needs and find its functions.",
        "cues": "Hidden / buried features, cannot find a setting or option",
        "impact": "Features exist but users cannot find them, so they believe the app lacks them.",
        "actions": [
            "Bring frequently searched features out of deep menus onto the main screen or a visible tab.",
            "Add in-app search that covers settings and features, not only content.",
            "Use recognisable icons with text labels; avoid icon-only buttons for important functions.",
            "Check analytics for features with low discovery and test where users expect to find them.",
        ],
        "keep": "Users can find what they need. Keep key features visible when the menu grows.",
        "metric": "Success rate and time in a 'find feature X' task.",
        "heuristic": "Recognition rather than recall; Visibility of system status",
    },
    "Navigation Rules": {
        "theme": "Findability & flow", "severity": 3, "icon": ":material/explore:",
        "standards": "FURPS+ / ISO 9241 navigation guidance",
        "definition": "How easily users move through the app and its structure.",
        "cues": "Easy / hard to navigate, menu structure, flow between sections",
        "impact": "Users get lost, cannot go back or need many steps to reach a section.",
        "actions": [
            "Use a standard bottom navigation bar for 3–5 top-level sections and keep it on every main screen.",
            "Make Back behave predictably and never lose the user's place or input when going back.",
            "Keep the structure shallow: any key screen within 3 taps of the home screen.",
            "Show where the user is (selected tab, titles, breadcrumbs in long flows).",
        ],
        "keep": "Users find the app easy to navigate. Keep the menu structure stable across updates.",
        "metric": "Number of navigation steps and back-tracks to reach key screens.",
        "heuristic": "User control and freedom; Consistency and standards",
    },
    "Consistency": {
        "theme": "Findability & flow", "severity": 2, "icon": ":material/sync_alt:",
        "standards": "FURPS+ consistency; ISO 9241-110 conformity with user expectations",
        "definition": "Uniform behaviour and design across screens, devices and versions.",
        "cues": "App vs. web vs. PC differences, inconsistent UI between versions",
        "impact": "Users must relearn the app on each device or after each update.",
        "actions": [
            "Maintain one design system (components, colours, wording) shared by app, web and tablet versions.",
            "Keep feature parity across platforms or say clearly which features exist where.",
            "Announce layout changes in updates and keep familiar controls in the same place.",
            "Review new screens against existing patterns before release.",
        ],
        "keep": "Users find the app consistent. Keep one design system across platforms.",
        "metric": "Number of differing patterns found in a cross-platform design audit.",
        "heuristic": "Consistency and standards",
    },
    "Self-Descriptiveness": {
        "theme": "Feedback & safety", "severity": 2.5, "icon": ":material/info:",
        "standards": "ISO 25010 (2023) Self-Descriptiveness; ISO 9241-110",
        "definition": "Whether the app makes its state, actions and results obvious without outside help.",
        "cues": "Missing feedback or notifications, unclear errors, unlabeled elements, misleading information",
        "impact": "Users do not know whether an action worked, what went wrong or what to do next.",
        "actions": [
            "Confirm every important action (sent, saved, paid) with clear visible feedback.",
            "Write error messages that say what happened and how to fix it, in plain words.",
            "Show progress and status for anything that takes more than a second.",
            "Label every control; make sure states (on/off, selected, disabled) look different.",
        ],
        "keep": "Users understand what the app is doing. Keep feedback clear for new features.",
        "metric": "Share of support tickets asking 'did it work?' or about unclear errors.",
        "heuristic": "Visibility of system status; Help users recognise, diagnose and recover from errors",
    },
    "User Error Protection": {
        "theme": "Feedback & safety", "severity": 3, "icon": ":material/shield:",
        "standards": "ISO 25010 User Error Protection",
        "definition": "How well the app protects users from making errors.",
        "cues": "Accidental taps or deletion, no undo, lost work, no confirmation before destructive action",
        "impact": "Users lose data, money or work through easy mistakes, which damages trust.",
        "actions": [
            "Add Undo for deletions and other destructive actions, or a short recovery window (trash, archive).",
            "Ask for confirmation before irreversible or costly actions, stating exactly what will happen.",
            "Save drafts and form input automatically so nothing is lost on errors or interruptions.",
            "Separate dangerous buttons from frequent ones and validate inputs before submission.",
        ],
        "keep": "Users feel safe from mistakes. Keep confirmations and undo for new actions.",
        "metric": "Rate of accidental actions and of 'undo' / 'restore' requests.",
        "heuristic": "Error prevention; User control and freedom",
    },
    "Accessibility & User Assistance": {
        "theme": "Inclusion & standards", "severity": 3, "icon": ":material/accessibility_new:",
        "standards": "ISO 25010 Accessibility; ISO 25010 (2023) User Assistance; FURPS+ online help",
        "definition": "Usability for people with a wide range of abilities, and help offered to users.",
        "cues": "Font size, readability, captions, screen readers, voice control, help and hints",
        "impact": "People with visual, motor or hearing needs, or who need help, are left out.",
        "actions": [
            "Support system font scaling and dark mode, and meet WCAG 2.2 AA colour contrast (4.5:1 for text).",
            "Label all controls for screen readers (TalkBack, VoiceOver) and test the main flows with them.",
            "Add captions or transcripts for audio and video content.",
            "Provide searchable in-app help, contextual hints and an easy way to reach support.",
        ],
        "keep": "Users find the app accessible and well supported. Include accessibility checks in every release.",
        "metric": "WCAG audit findings; screen-reader task success.",
        "heuristic": "Help and documentation; Flexibility and efficiency of use",
    },
    "Inclusivity": {
        "theme": "Inclusion & standards", "severity": 2, "icon": ":material/public:",
        "standards": "ISO 25010 (2023) Inclusivity",
        "definition": "Usability for people of diverse backgrounds, languages, regions and ages.",
        "cues": "Language support, country/region availability, local content, age groups",
        "impact": "Users in some languages, regions or age groups cannot use the app comfortably.",
        "actions": [
            "Add the languages users ask for, including right-to-left layouts (Urdu, Arabic) where relevant.",
            "Localise formats (dates, currency, phone numbers, addresses) and regional content.",
            "Offer a simple mode for older or less experienced users.",
            "Check which countries or regions are blocked and explain unavailable features clearly.",
        ],
        "keep": "Users feel the app is made for them. Keep localisation in step with new features.",
        "metric": "Share of users on a supported language; ratings per region.",
        "heuristic": "Match between system and the real world",
    },
    "Usability Compliance": {
        "theme": "Inclusion & standards", "severity": 2, "icon": ":material/rule:",
        "standards": "ISO 9126 Usability compliance",
        "definition": "Adherence to usability standards, platform conventions and guidelines.",
        "cues": "Not following Android/iOS/Material conventions, non-native feel",
        "impact": "The app feels foreign and breaks habits users bring from other apps.",
        "actions": [
            "Follow Material Design 3 on Android and Apple's Human Interface Guidelines on iOS.",
            "Use native controls for gestures, back navigation, sharing, pickers and permissions.",
            "Respect system settings: dark mode, font size, language and notification preferences.",
            "Audit screens against the platform guidelines before each major release.",
        ],
        "keep": "Users find the app follows platform conventions. Keep using native patterns.",
        "metric": "Deviations found in a platform-guideline audit.",
        "heuristic": "Consistency and standards",
    },
    "Attractiveness": {
        "theme": "Look & feel", "severity": 1.5, "icon": ":material/palette:",
        "standards": "ISO 9126 Attractiveness; ISO 25010 user interface aesthetics",
        "definition": "How pleasing and satisfying the interface looks.",
        "cues": "Looks, layout, colors, themes, dark mode, design quality",
        "impact": "An unattractive or dated interface lowers trust and perceived quality.",
        "actions": [
            "Refresh the visual design with a consistent colour palette, spacing scale and typography.",
            "Offer a dark theme and make sure both themes are equally polished.",
            "Remove visual noise (too many colours, borders and banners) to give content room.",
            "Ask users to compare redesign options (A/B or preference tests) before rolling out.",
        ],
        "keep": "Users like the look of the app. Keep the design system consistent as features are added.",
        "metric": "Ratings and reviews mentioning design; preference tests.",
        "heuristic": "Aesthetic and minimalist design",
    },
    "User Engagement": {
        "theme": "Look & feel", "severity": 1.5, "icon": ":material/favorite:",
        "standards": "ISO 25010 (2023) User Engagement; FURPS+ satisfaction",
        "definition": "How engaging, motivating and enjoyable the app is to use.",
        "cues": "Fun, addictive, game-like, motivating, boring",
        "impact": "Users lose interest and stop returning.",
        "actions": [
            "Show progress and achievements that relate to the user's own goals.",
            "Personalise content and reminders, and let users control how often they are notified.",
            "Add small moments of delight (animations, milestones) without slowing tasks down.",
            "Avoid manipulative patterns (forced streaks, guilt prompts); they cause backlash in reviews.",
        ],
        "keep": "Users enjoy using the app. Keep engagement features respectful and optional.",
        "metric": "Retention after 7 and 30 days; session frequency.",
        "heuristic": "Aesthetic and minimalist design; User control and freedom",
    },
    "No Concern": {
        "theme": "No usability issue", "severity": 0, "icon": ":material/check_circle:",
        "standards": "—",
        "definition": "The review raises no usability issue.",
        "cues": "Functional bugs, crashes, performance, pricing, delivery, customer service, content quality",
        "impact": "Not a usability matter. It may still matter for reliability, performance or business teams.",
        "actions": [
            "Route the review to the team that owns it: crashes and bugs to engineering, pricing to product, service to support.",
            "Track it outside the usability backlog so usability metrics stay clean.",
        ],
        "keep": "General praise. No usability action needed.",
        "metric": "—",
        "heuristic": "—",
    },
}


def load_definitions(csv_path):
    """Override definitions, standards and cues with the dataset's own 'Label Definitions' sheet if present."""
    import os
    import pandas as pd
    if not csv_path or not os.path.exists(csv_path):
        return
    d = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in d.columns}
    for _, r in d.iterrows():
        name = str(r[cols.get("label", d.columns[0])]).strip()
        if name in LABELS:
            for key, col in [("definition", "definition"), ("standards", "source standard(s)"), ("cues", "typical cues in reviews")]:
                if col in cols and isinstance(r[cols[col]], str) and r[cols[col]].strip():
                    LABELS[name][key] = r[cols[col]].strip()


def info(label):
    return LABELS.get(label, {**LABELS["No Concern"], "definition": label, "theme": "No usability issue"})


def theme_of(label):
    return THEMES[info(label)["theme"]]
