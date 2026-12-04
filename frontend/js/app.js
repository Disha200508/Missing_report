/* MPIS frontend - bilingual (English / Hindi) single-page app */
const $app = document.getElementById("app");
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

const I18N = {
  en: {
    pageTitle: "MPIS – Missing Person Identification System",
    navRegister: "Report missing",
    navReport: "Report a sighting",
    navTrack: "Track a case",
    navAdmin: "Admin login",
    footerOrg: "Govt. Women's Institute of Technology · Major Project 2026",
    footerNote: "AI suggestions are only leads. Every match is reviewed by a trained person before anyone is contacted.",
    heroTitle: "Helping families find their missing loved ones, faster.",
    heroSub: "Register a missing person, or report someone you have seen. Our face-matching system compares photos in seconds and passes possible matches to administrators to verify.",
    btnReportMissing: "Report a missing person",
    btnSawSomeone: "I saw someone",
    statCases: "Cases registered",
    statSightings: "Sightings reported",
    statVerified: "Verified matches",
    howItWorks: "How it works",
    step1Title: "Register or report",
    step1Text: "Upload a clear photo with a few details. Families register cases; anyone can report a sighting.",
    step2Title: "AI compares faces",
    step2Text: "The face is detected, converted to a numerical fingerprint and compared against every stored record.",
    step3Title: "Humans verify",
    step3Text: "Possible matches go to authorized administrators. Nothing is acted on until confirmed.",
    step4Title: "Family is alerted",
    step4Text: "Once verified, the family or authority is notified by WhatsApp, SMS or email.",
    privacyTitle: "Privacy first:",
    privacyBody: "photos are only visible to authorized administrators. Public users never see other people's photos or match results.",
    photoLabel: "Photo *",
    photoHint: "Clear, front-facing, good light. All image formats supported, max 10 MB.",
    analyzingBtn: "Analysing photo…",
    assigningId: "Assigning…",
    regTitle: "Report a missing person",
    regSub: "Fill in what you know. Only the name, a photo and a way to contact you are required.",
    caseIdLabel: "Case ID:",
    fullName: "Full name *",
    age: "Age",
    gender: "Gender",
    selectOpt: "Select",
    female: "Female",
    male: "Male",
    other: "Other",
    dateMissing: "Date missing",
    lastSeen: "Last seen location",
    lastSeenPh: "Area, city",
    marks: "Identifying marks / clothing",
    contactHeading: "Your contact details",
    contactNotice: "Used only to alert you once admin verifies a match.",
    yourName: "Your name",
    phoneStar: "Phone *",
    email: "Email",
    alertLangLabel: "Preferred WhatsApp / Email Alert Language",
    alertLangHint: "Match alerts will be sent automatically in the language you choose.",
    regSubmit: "Register case",
    regSuccessTitle: "Report submitted",
    regSuccessModalLabel: "Missing Person Case ID",
    regSuccessText: "Please save this ID. You can use it to track the status of your case. We will contact you if an administrator verifies a possible match.",
    regSuccessModalBody: "Your missing person report has been submitted. Save this ID to track your case.",
    trackCaseBtn: "Track case",
    okBtn: "OK",
    sightTitle: "Report a sighting",
    sightSub: "Found someone who may be lost or missing? Upload a photo and tell us where they are.",
    sightIdLabel: "Sighting ID:",
    whereSeen: "Where was the person seen? *",
    whereSeenPh: "e.g. Railway station, Dehradun",
    detailsLabel: "Details",
    detailsPh: "Condition, clothing, who they are with…",
    reporterName: "Your name",
    reporterContact: "Your phone / email",
    emergencyNotice: "If someone is in danger or needs urgent help, call the emergency number 112 first.",
    sightSubmit: "Submit report",
    sightModalLabel: "Sighting Reference ID",
    trackTitle: "Track a case",
    trackIdLabel: "Case ID",
    trackCheck: "Check status",
    trackResultPrefix: "Case",
    trackIs: "is",
    trackLastUpdated: "Last updated",
    adminLoginTitle: "Admin login",
    username: "Username",
    password: "Password",
    loginBtn: "Log in",
    dashboardTitle: "Dashboard",
    signedInAs: "Signed in as",
    logoutBtn: "Log out",
    tabMatches: "Match review",
    tabCases: "Cases",
    tabSightings: "Sightings",
    tabAlerts: "Alerts",
    matchAlertPrefix: "Match alert:",
    reviewMatchesBtn: "Review matches",
    ovPending: "Matches awaiting review",
    ovTotal: "Total cases",
    ovActive: "Active cases",
    ovSightings: "Sightings",
    optPending: "Pending review",
    optVerified: "Verified",
    optRejected: "Rejected",
    enlargeHint: "🔍 Enlarge",
    clickEnlarge: "🔍 Click to enlarge",
    verifyNotifyBtn: "✓ Verify & notify family",
    rejectBtn: "✕ Not the same person",
    viewReportBtn: "View full report",
    searchCasesPh: "Search name, place or ID",
    allStatuses: "All statuses",
    loading: "Loading…",
    loadingReport: "Loading full report…",
    backToAlerts: "← Back to Alerts",
    backToDash: "Back to Dashboard",
    sendCustomAlertBtn: "↻ Send personalized WhatsApp / Email alert",
    markNotSameBtn: "✕ Mark as not the same person",
    reopenBtn: "↺ Reopen for review",
    confirmReject: "Mark this match as NOT the same person?",
    modalVerifyTitle: "Verify Match & Personalize Family Alert",
    modalResendTitle: "Personalize WhatsApp / Email Alert",
    modalVerifyBtn: "✓ Verify & Send Alert",
    modalSendNowBtn: "↻ Send Alert Now",
    modalCancelBtn: "Cancel",
    modalOpenWaBtn: "💬 Open in WhatsApp",
    modalMsgLabel: "Personalized WhatsApp & Email Message",
    modalPrefLangBadge: "Reporter's chosen alert language:",
    modalSwitchEn: "English template",
    modalSwitchHi: "हिंदी टेम्पलेट",
    modalHelper: "Edit the message above as needed. Automated WhatsApp sends your full text when a 24-hour Twilio WhatsApp session is active, or click Open in WhatsApp to send directly from your own WhatsApp.",
    modalEmptyMsg: "Please enter a message before sending.",
    sendingText: "Sending…",
    missingReportHeading: "Missing Person Report",
    sightingReportHeading: "Sighting Report",
    timelineHeading: "Case Timeline",
    alertsForMatchHeading: "Alerts Sent for This Match",
    noAlertsYet: "No family alerts sent for this match yet.",
    noPendingAlerts: "No pending probable-match alerts.",
    adminMatchAlerts: "Admin Match Alerts",
    familyNotifsSent: "Family Notifications Sent",
    posterBtn: "📄 Download / Share Missing Poster + QR",
    useGpsBtn: "📍 Use my current location",
    gpsLocating: "Getting GPS…",
    gpsSavedPrefix: "GPS captured:",
    gpsUnsupported: "Location access is not available in this browser.",
    gpsDenied: "Could not access your GPS location. Please allow location permission or type the address manually.",
    qrCaseBanner: "Reporting sighting from Missing Person Poster QR for Case",
    stepReg: "Case Registered",
    stepAi: "AI Face Scan Active",
    stepReview: "Admin Review",
    stepVerified: "Match Verified",
    refreshStatusBtn: "↻ Refresh live status",
    autoRefreshLabel: "Auto-refresh (15s)",
    liveTimelineHeading: "Live Case Activity Timeline",
    privacyTimelineNote: "For privacy protection, matched photos and third-party contact details remain restricted to authorized administrators.",
    exportPdfBtn: "📄 Export Report as PDF",
    viewMapLink: "🗺 View on Map",
    regEmailSentBanner: "📧 A confirmation email with your Case ID, tracking link, and next steps has been sent to",
    regNextStepsTitle: "Recommended Next Steps:",
    regNextStep1: "Save your Case ID above to check live investigation progress anytime.",
    regNextStep2: "Download & print the Missing Person Poster + QR Code below and share it on community WhatsApp groups.",
    regNextStep3: "Keep your registered email and phone/WhatsApp active for instant alerts once verified.",
    trackUnderReviewTitle: "Case Under Process — Potential Lead Under Admin Review",
    trackUnderReviewMsg: "Your report is currently under active process. Our AI system flagged a potential sighting match and an administrator is reviewing it carefully before alerting your family.",
    trackOngoingTitle: "Investigation Currently Under Process",
    trackOngoingMsg: "Your case is active and under process. Our AI biometric engine is continuously comparing every new public sighting photo against your missing person report.",
    trackVerifiedTitle: "Match Verified! Information Sent to Registered Contact",
    trackVerifiedMsg: "A sighting match for this case has been verified by an administrator, and the information has been dispatched to your registered contact details:",
    trackSentToEmail: "Registered Email:",
    trackSentToPhone: "Registered Phone / WhatsApp:",
    trackSentChannels: "Channels notified:",
    trackClosedTitle: "Case Closed / Resolved",
    trackClosedMsg: "This case has been marked closed / resolved by an administrator.",
    ongoingPosterTitle: "Investigation Still Going On — Create & Print Poster + QR",
    ongoingPosterDesc: "You can generate an updated bilingual Missing Person Poster with a scan-to-report QR code to print or share on WhatsApp while the investigation is active.",
    posterVerifyLabel: "Enter last 4 digits of registered phone or registered email to unlock poster:",
    posterVerifyPh: "e.g. 3393 or email@example.com",
    posterCreateBtn: "📄 Create / Print Missing Poster + QR",
    exportBtnAll: "⬇ Export",
    exportModalTitleCases: "Select & Export Cases",
    exportModalTitleSightings: "Select & Export Sightings",
    exportScopeLabel: "Rows to export:",
    exportScopeSelected: "Only checked rows",
    exportScopeAll: "All matching records",
    exportFormatsLabel: "Formats to export at a time (select 1 or all):",
    exportFieldsLabel: "Columns / options to include:",
    exportAllCols: "Select All",
    exportNoneCols: "Clear",
    exportNowBtn: "⬇ Download Export",
    exportEmptyErr: "Please choose at least one column and one format.",
    ageWhenMissing: "Age when missing",
    currentAgeLabel: "What is their current age?",
    currentAgeHint: "Auto-estimated from age when missing & date missing; adjust if known.",
    dateMissingQuestion: "When did they go missing?",
    yearsMissingPrefix: "Missing duration:",
    yearsSuffix: "years",
    ageProgActiveNote: "Missing more than 5 years: our AI will generate an age-progressed image (visible strictly to investigators in reports) to improve matching.",
    ageProgSkipNote: "Missing 5 years or less: standard photo matching will be used (age progression applies only above 5 years).",
    sketchCheckLabel: "This uploaded image is a hand-drawn / forensic sketch",
    sketchAutoHint: "Our system also checks automatically whether an uploaded image is a sketch and generates a reconstructed view only for investigators.",
    aiVisualsHeading: "Investigator-Only AI Generated Visuals (Confidential)",
    aiAgedTitle: "AI Age-Progressed Estimate",
    aiCaseSketchTitle: "Case Sketch Reconstruction",
    aiSightSketchTitle: "Sighting Sketch Reconstruction",
    viaDirect: "Direct Photo Match",
    viaAged: "Matched via AI Age Progression (>5 yrs)",
    viaSketch: "Matched via Sketch-to-Face AI",
    viaSketchAged: "Matched via Sketch + Age Progression",
  },
  hi: {
    pageTitle: "MPIS – लापता व्यक्ति पहचान प्रणाली",
    navRegister: "लापता की रिपोर्ट करें",
    navReport: "देखे जाने की रिपोर्ट करें",
    navTrack: "केस ट्रैक करें",
    navAdmin: "एडमिन लॉगिन",
    footerOrg: "गवर्नमेंट विमेंस इंस्टीट्यूट ऑफ टेक्नोलॉजी · मेजर प्रोजेक्ट 2026",
    footerNote: "AI सुझाव केवल एक सहायता हैं। किसी से भी संपर्क करने से पहले हर मिलान की समीक्षा प्रशिक्षित अधिकारी द्वारा की जाती है।",
    heroTitle: "परिवारों को उनके लापता प्रियजनों से तेज़ी से मिलाने में मदद।",
    heroSub: "लापता व्यक्ति की रिपोर्ट दर्ज करें, या यदि आपने किसी को देखा है तो जानकारी दें। हमारी फेस-मैचिंग प्रणाली सेकंडों में फोटो की तुलना करती है और संभावित मिलान एडमिन को सत्यापन के लिए भेजती है।",
    btnReportMissing: "लापता व्यक्ति की रिपोर्ट करें",
    btnSawSomeone: "मैंने किसी को देखा है",
    statCases: "दर्ज केस",
    statSightings: "देखे जाने की रिपोर्ट",
    statVerified: "सत्यापित मिलान",
    howItWorks: "यह कैसे काम करता है",
    step1Title: "रिपोर्ट दर्ज करें",
    step1Text: "कुछ विवरण के साथ स्पष्ट फोटो अपलोड करें। परिवार केस दर्ज करते हैं; कोई भी व्यक्ति देखे जाने की रिपोर्ट दे सकता है।",
    step2Title: "AI चेहरे की तुलना करता है",
    step2Text: "चेहरे की पहचान कर उसे एक डिजिटल फिंगरप्रिंट में बदला जाता है और सभी रिकॉर्ड से मिलान किया जाता है।",
    step3Title: "अधिकारी सत्यापन करते हैं",
    step3Text: "संभावित मिलान अधिकृत एडमिन के पास जाते हैं। पुष्टि होने तक कोई कार्रवाई नहीं की जाती।",
    step4Title: "परिवार को सूचना",
    step4Text: "सत्यापित होने पर परिवार को व्हाट्सएप, SMS या ईमेल द्वारा तुरंत सूचित किया जाता है।",
    privacyTitle: "गोपनीयता प्राथमिकता:",
    privacyBody: "फोटो केवल अधिकृत एडमिन को ही दिखाई देते हैं। आम उपयोगकर्ता दूसरों की फोटो या मिलान परिणाम कभी नहीं देख सकते।",
    photoLabel: "फोटो *",
    photoHint: "साफ, सामने से ली गई, अच्छी रोशनी वाली फोटो। सभी इमेज फॉर्मेट समर्थित, अधिकतम 10 MB।",
    analyzingBtn: "फोटो की जाँच हो रही है…",
    assigningId: "आईडी तैयार हो रही है…",
    regTitle: "लापता व्यक्ति की रिपोर्ट करें",
    regSub: "जो जानकारी उपलब्ध है वह भरें। केवल नाम, एक फोटो और संपर्क विवरण आवश्यक हैं।",
    caseIdLabel: "केस आईडी:",
    fullName: "पूरा नाम *",
    age: "उम्र",
    gender: "लिंग",
    selectOpt: "चुनें",
    female: "महिला",
    male: "पुरुष",
    other: "अन्य",
    dateMissing: "लापता होने की तारीख",
    lastSeen: "अंतिम बार देखे जाने का स्थान",
    lastSeenPh: "क्षेत्र, शहर",
    marks: "पहचान चिह्न / कपड़े",
    contactHeading: "आपका संपर्क विवरण",
    contactNotice: "एडमिन द्वारा मिलान सत्यापित होने पर ही आपको सूचित करने के लिए उपयोग किया जाता है।",
    yourName: "आपका नाम",
    phoneStar: "फ़ोन नंबर *",
    email: "ईमेल",
    alertLangLabel: "व्हाट्सएप / ईमेल सूचना की भाषा चुनें",
    alertLangHint: "मिलान की पुष्टि होने पर व्हाट्सएप और ईमेल संदेश इसी भाषा में भेजा जाएगा।",
    regSubmit: "केस दर्ज करें",
    regSuccessTitle: "रिपोर्ट सबमिट हो गई",
    regSuccessModalLabel: "लापता व्यक्ति केस आईडी",
    regSuccessText: "कृपया यह आईडी सुरक्षित रखें। इसका उपयोग आप अपने केस की स्थिति ट्रैक करने के लिए कर सकते हैं। संभावित मिलान सत्यापित होने पर हम आपसे संपर्क करेंगे।",
    regSuccessModalBody: "आपकी लापता व्यक्ति की रिपोर्ट दर्ज हो गई है। केस ट्रैक करने के लिए यह आईडी सहेजें।",
    trackCaseBtn: "केस ट्रैक करें",
    okBtn: "ठीक है",
    sightTitle: "देखे जाने की रिपोर्ट करें",
    sightSub: "क्या आपने किसी खोए या लापता व्यक्ति को देखा है? फोटो अपलोड करें और स्थान बताएं।",
    sightIdLabel: "साइटिंग आईडी:",
    whereSeen: "व्यक्ति को कहाँ देखा गया? *",
    whereSeenPh: "जैसे: रेलवे स्टेशन, देहरादून",
    detailsLabel: "विवरण",
    detailsPh: "स्थिति, कपड़े, किसके साथ थे…",
    reporterName: "आपका नाम",
    reporterContact: "आपका फ़ोन / ईमेल",
    emergencyNotice: "यदि कोई खतरे में है या तत्काल सहायता की आवश्यकता है, तो पहले आपातकालीन नंबर 112 पर कॉल करें।",
    sightSubmit: "रिपोर्ट सबमिट करें",
    sightModalLabel: "साइटिंग संदर्भ आईडी",
    trackTitle: "केस ट्रैक करें",
    trackIdLabel: "केस आईडी",
    trackCheck: "स्थिति देखें",
    trackResultPrefix: "केस",
    trackIs: "की स्थिति:",
    trackLastUpdated: "अंतिम अपडेट",
    adminLoginTitle: "एडमिन लॉगिन",
    username: "यूज़रनेम",
    password: "पासवर्ड",
    loginBtn: "लॉग इन करें",
    dashboardTitle: "डैशबोर्ड",
    signedInAs: "लॉग इन:",
    logoutBtn: "लॉग आउट",
    tabMatches: "मिलान समीक्षा",
    tabCases: "केस",
    tabSightings: "देखे गए मामले",
    tabAlerts: "अलर्ट",
    matchAlertPrefix: "मिलान सूचना:",
    reviewMatchesBtn: "मिलान देखें",
    ovPending: "समीक्षा के लिए मिलान",
    ovTotal: "कुल केस",
    ovActive: "सक्रिय केस",
    ovSightings: "देखे गए मामले",
    optPending: "समीक्षा बाकी",
    optVerified: "सत्यापित",
    optRejected: "अस्वीकृत",
    enlargeHint: "🔍 बड़ा देखें",
    clickEnlarge: "🔍 बड़ा देखने के लिए क्लिक करें",
    verifyNotifyBtn: "✓ सत्यापित करें और परिवार को सूचित करें",
    rejectBtn: "✕ एक ही व्यक्ति नहीं है",
    viewReportBtn: "पूरी रिपोर्ट देखें",
    searchCasesPh: "नाम, स्थान या आईडी खोजें",
    allStatuses: "सभी स्थितियाँ",
    loading: "लोड हो रहा है…",
    loadingReport: "पूरी रिपोर्ट लोड हो रही है…",
    backToAlerts: "← अलर्ट पर वापस जाएं",
    backToDash: "डैशबोर्ड पर वापस जाएं",
    sendCustomAlertBtn: "↻ व्यक्तिगत व्हाट्सएप / ईमेल संदेश भेजें",
    markNotSameBtn: "✕ एक ही व्यक्ति नहीं मानें",
    reopenBtn: "↺ पुनः समीक्षा के लिए खोलें",
    confirmReject: "क्या आप इस मिलान को अलग व्यक्ति के रूप में चिह्नित करना चाहते हैं?",
    modalVerifyTitle: "मिलान सत्यापित करें और संदेश संपादित करें",
    modalResendTitle: "व्हाट्सएप / ईमेल संदेश संपादित करें",
    modalVerifyBtn: "✓ सत्यापित करें और संदेश भेजें",
    modalSendNowBtn: "↻ अभी संदेश भेजें",
    modalCancelBtn: "रद्द करें",
    modalOpenWaBtn: "💬 व्हाट्सएप में खोलें",
    modalMsgLabel: "व्यक्तिगत व्हाट्सएप और ईमेल संदेश",
    modalPrefLangBadge: "रिपोर्टर द्वारा चुनी गई भाषा:",
    modalSwitchEn: "English template",
    modalSwitchHi: "हिंदी टेम्पलेट",
    modalHelper: "आप आवश्यकतानुसार ऊपर संदेश बदल सकते हैं। 24 घंटे का ट्विलियो व्हाट्सएप सत्र सक्रिय होने पर पूरा संदेश स्वतः भेजा जाएगा, या सीधे अपने व्हाट्सएप से भेजने के लिए 'व्हाट्सएप में खोलें' चुनें।",
    modalEmptyMsg: "कृपया भेजने से पहले एक संदेश लिखें।",
    sendingText: "भेजा जा रहा है…",
    missingReportHeading: "लापता व्यक्ति रिपोर्ट",
    sightingReportHeading: "देखे जाने की रिपोर्ट",
    timelineHeading: "केस टाइमलाइन",
    alertsForMatchHeading: "इस मिलान के लिए भेजे गए अलर्ट",
    noAlertsYet: "इस मिलान के लिए अभी कोई पारिवारिक अलर्ट नहीं भेजा गया है।",
    noPendingAlerts: "समीक्षा के लिए कोई संभावित मिलान अलर्ट नहीं है।",
    adminMatchAlerts: "एडमिन मिलान अलर्ट",
    familyNotifsSent: "परिवार को भेजी गई सूचनाएं",
    posterBtn: "📄 शेयर करने योग्य पोस्टर और QR डाउनलोड करें",
    useGpsBtn: "📍 मेरा वर्तमान स्थान उपयोग करें",
    gpsLocating: "स्थान खोजा जा रहा है…",
    gpsSavedPrefix: "GPS स्थान सहेजा गया:",
    gpsUnsupported: "इस ब्राउज़र में लोकेशन सुविधा उपलब्ध नहीं है।",
    gpsDenied: "आपका GPS स्थान प्राप्त नहीं हो सका। कृपया लोकेशन अनुमति दें या पता स्वयं लिखें।",
    qrCaseBanner: "लापता व्यक्ति के पोस्टर QR कोड से रिपोर्ट की जा रही है — केस:",
    stepReg: "केस दर्ज",
    stepAi: "AI फेस स्कैन सक्रिय",
    stepReview: "एडमिन समीक्षा",
    stepVerified: "मिलान सत्यापित",
    refreshStatusBtn: "↻ लाइव स्थिति रीफ़्रेश करें",
    autoRefreshLabel: "ऑटो-रीफ़्रेश (15 सेकंड)",
    liveTimelineHeading: "लाइव केस गतिविधि टाइमलाइन",
    privacyTimelineNote: "गोपनीयता सुरक्षा के लिए, मिलान की गई फोटो और संपर्क विवरण केवल अधिकृत एडमिन तक सीमित रहते हैं।",
    exportPdfBtn: "📄 PDF रिपोर्ट डाउनलोड करें",
    viewMapLink: "🗺 मैप पर देखें",
    regEmailSentBanner: "📧 आपकी केस आईडी, लाइव ट्रैकिंग लिंक और अगले कदमों की पुष्टि ईमेल पर भेज दी गई है:",
    regNextStepsTitle: "आगे के आवश्यक कदम:",
    regNextStep1: "लाइव जांच प्रगति देखने के लिए अपनी केस आईडी ऊपर से सुरक्षित रखें।",
    regNextStep2: "नीचे दिए बटन से QR कोड वाला लापता पोस्टर डाउनलोड/प्रिंट करें और व्हाट्सएप ग्रुप व आसपास साझा करें।",
    regNextStep3: "मिलान की पुष्टि होने पर तुरंत सूचना पाने के लिए अपना पंजीकृत ईमेल और फ़ोन/व्हाट्सएप सक्रिय रखें।",
    trackUnderReviewTitle: "केस प्रक्रियाधीन है — संभावित मिलान एडमिन समीक्षा में है",
    trackUnderReviewMsg: "आपकी रिपोर्ट सक्रिय प्रक्रिया में है। हमारी AI प्रणाली ने एक संभावित संकेत पाया है और परिवार को सूचित करने से पहले एडमिन द्वारा इसकी जांच की जा रही है।",
    trackOngoingTitle: "जांच अभी प्रक्रियाधीन है (Under Process)",
    trackOngoingMsg: "आपका केस सक्रिय है और जांच चल रही है। हमारी AI फेस-मैचिंग प्रणाली हर नई रिपोर्ट की फोटो का मिलान आपके केस से लगातार कर रही है।",
    trackVerifiedTitle: "मिलान सत्यापित! सूचना पंजीकृत ईमेल और नंबर पर भेज दी गई है",
    trackVerifiedMsg: "इस केस के लिए एक मिलान एडमिन द्वारा सत्यापित किया जा चुका है और पूरी जानकारी आपके पंजीकृत संपर्क विवरण पर भेज दी गई है:",
    trackSentToEmail: "पंजीकृत ईमेल:",
    trackSentToPhone: "पंजीकृत फ़ोन / व्हाट्सएप:",
    trackSentChannels: "सूचना के माध्यम:",
    trackClosedTitle: "केस बंद / निस्तारित",
    trackClosedMsg: "इस केस को एडमिन द्वारा निस्तारित / बंद के रूप में चिह्नित किया गया है।",
    ongoingPosterTitle: "जांच अभी जारी है — लापता पोस्टर और QR कोड बनाएं",
    ongoingPosterDesc: "जब तक जांच चल रही है, आप प्रिंट करने या व्हाट्सएप पर साझा करने के लिए QR कोड वाला लापता व्यक्ति पोस्टर बना सकते हैं।",
    posterVerifyLabel: "पोस्टर बनाने के लिए पंजीकृत फ़ोन के अंतिम 4 अंक या पंजीकृत ईमेल दर्ज करें:",
    posterVerifyPh: "जैसे: 3393 या email@example.com",
    posterCreateBtn: "📄 लापता पोस्टर और QR बनाएं / प्रिंट करें",
    exportBtnAll: "⬇ एक्सपोर्ट करें",
    exportModalTitleCases: "केस चुनें और एक्सपोर्ट करें",
    exportModalTitleSightings: "साइटिंग्स चुनें और एक्सपोर्ट करें",
    exportScopeLabel: "कौन सी पंक्तियाँ एक्सपोर्ट करें:",
    exportScopeSelected: "केवल चुनी गई पंक्तियाँ",
    exportScopeAll: "सभी रिकॉर्ड",
    exportFormatsLabel: "एक साथ कौन से फॉर्मेट डाउनलोड करें (1 या सभी चुनें):",
    exportFieldsLabel: "शामिल करने के लिए विकल्प / कॉलम चुनें:",
    exportAllCols: "सभी चुनें",
    exportNoneCols: "हटाएं",
    exportNowBtn: "⬇ एक्सपोर्ट डाउनलोड करें",
    exportEmptyErr: "कृपया कम से कम एक कॉलम और एक फॉर्मेट चुनें।",
    ageWhenMissing: "लापता होते समय उम्र",
    currentAgeLabel: "वर्तमान अनुमानित उम्र क्या है?",
    currentAgeHint: "लापता होने की तारीख और पुरानी उम्र से स्वतः अनुमानित; यदि पता हो तो बदलें।",
    dateMissingQuestion: "वे कब लापता हुए थे?",
    yearsMissingPrefix: "लापता अवधि:",
    yearsSuffix: "वर्ष",
    ageProgActiveNote: "5 वर्ष से अधिक समय से लापता: बेहतर पहचान के लिए AI द्वारा वर्तमान उम्र का अनुमानित चेहरा बनाया जाएगा (केवल जांचकर्ता रिपोर्ट में दिखाई देगा)।",
    ageProgSkipNote: "5 वर्ष या उससे कम समय: सामान्य फोटो मिलान का उपयोग होगा (एज प्रोग्रेशन केवल 5 वर्ष से अधिक पर लागू होता है)।",
    sketchCheckLabel: "अपलोड की गई तस्वीर हाथ से बना / फॉरेंसिक स्केच है",
    sketchAutoHint: "हमारी प्रणाली स्वचालित रूप से भी स्केच की पहचान करती है और केवल जांचकर्ताओं के लिए पुनर्निर्मित चित्र तैयार करती है।",
    aiVisualsHeading: "केवल जांचकर्ता हेतु AI जनित चित्र (गोपनीय)",
    aiAgedTitle: "AI वर्तमान आयु अनुमानित चित्र",
    aiCaseSketchTitle: "केस स्केच पुनर्निर्माण",
    aiSightSketchTitle: "साइटिंग स्केच पुनर्निर्माण",
    viaDirect: "सीधा फोटो मिलान",
    viaAged: "AI आयु-प्रगति द्वारा मिलान (>5 वर्ष)",
    viaSketch: "स्केच-टू-फेस AI द्वारा मिलान",
    viaSketchAged: "स्केच + आयु-प्रगति मिलान",
  }
};

let lang = localStorage.getItem("mpis_lang") === "hi" ? "hi" : "en";
const t = key => (I18N[lang] && I18N[lang][key]) || I18N.en[key] || key;

function buildAlertTemplates({ contactName, personName, caseCode, loc }){
  const enContact = contactName || "Family";
  const hiContact = contactName || "परिवार";
  const enPerson = personName || "the missing person";
  const hiPerson = personName || "लापता व्यक्ति";
  const enLoc = loc || "the reported area";
  const hiLoc = loc || "रिपोर्ट किया गया क्षेत्र";
  return {
    en: `Dear ${enContact}, MPIS Update: A possible sighting of ${enPerson} (${caseCode}) has been verified near ${enLoc}. An officer will contact you shortly. Track case: https://missing-report.onrender.com/#/track`,
    hi: `नमस्ते ${hiContact}, MPIS सूचना: ${hiPerson} (${caseCode}) के संभावित देखे जाने की पुष्टि ${hiLoc} के पास हुई है। हमारे अधिकारी शीघ्र आपसे संपर्क करेंगे। केस ट्रैक करें: https://missing-report.onrender.com/#/track`,
  };
}

function applyChromeLanguage(){
  document.documentElement.lang = lang;
  document.title = t("pageTitle");
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const key = el.getAttribute("data-i18n");
    if (key) el.textContent = t(key);
  });
  document.querySelectorAll(".lang-switch button[data-lang]").forEach(btn => {
    btn.classList.toggle("on", btn.dataset.lang === lang);
  });
}

document.querySelectorAll(".lang-switch button[data-lang]").forEach(btn => {
  btn.onclick = () => {
    const nextLang = btn.dataset.lang === "hi" ? "hi" : "en";
    if (nextLang === lang) return;
    lang = nextLang;
    localStorage.setItem("mpis_lang", lang);
    applyChromeLanguage();
    router();
  };
});

function toast(msg){
  const el = document.getElementById("toast");
  el.textContent = msg; el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 3200);
}

function openLightbox(src, caption = ""){
  if (!src) return;
  const existing = document.getElementById("active-lightbox");
  if (existing) existing.remove();
  const lb = document.createElement("div");
  lb.id = "active-lightbox";
  lb.className = "lightbox";
  lb.innerHTML = `
    <div class="lightbox-box">
      <button class="lightbox-close" aria-label="Close">✕</button>
      <img class="lightbox-img" src="${src}" alt="Enlarged photo">
      ${caption ? `<div class="lightbox-cap">${esc(caption)}</div>` : ""}
    </div>`;
  document.body.appendChild(lb);
  const close = () => {
    document.removeEventListener("keydown", onKey);
    lb.remove();
  };
  const onKey = e => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", onKey);
  lb.onclick = e => {
    if (e.target === lb || e.target.closest(".lightbox-close")) close();
  };
}

document.addEventListener("click", e => {
  const trigger = e.target.closest("[data-zoom]");
  if (trigger) {
    e.stopPropagation();
    openLightbox(trigger.dataset.zoom, trigger.dataset.cap);
  }
});

async function api(path, opts = {}){
  const res = await fetch("/api" + path, opts);
  let data = {};
  try { data = await res.json(); } catch(e){}
  if (!res.ok) {
    const message = data.details ? `${data.error} [Details: ${data.details}]` : (data.error || `Request failed (HTTP ${res.status})`);
    throw Object.assign(new Error(message), { status: res.status });
  }
  return data;
}
const postJSON = (p, body) => api(p, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body||{})});
const img = n => "/api/admin/images/" + String(n || "").split("/").map(encodeURIComponent).join("/");

/* ------------------------------------------------ router */
let liveTrackTimer = null;
const routes = {"/": home, "/register": registerPage, "/report": reportPage, "/track": trackPage, "/admin": adminPage};
function getRouteInfo(){
  const raw = location.hash.replace("#","") || "/";
  const [path, queryStr] = raw.split("?");
  return { path: path || "/", params: new URLSearchParams(queryStr || "") };
}
function router(){
  if (liveTrackTimer) { clearInterval(liveTrackTimer); liveTrackTimer = null; }
  applyChromeLanguage();
  const { path, params } = getRouteInfo();
  const reportMatch = path.match(/^\/admin\/report\/(\d+)$/);
  const caseReportMatch = path.match(/^\/admin\/case\/(\d+)$/);
  if (reportMatch) {
    reportDetailPage(reportMatch[1]);
  } else if (caseReportMatch) {
    caseReportPage(caseReportMatch[1]);
  } else {
    (routes[path] || home)(params);
  }
  document.querySelectorAll("nav a").forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#"+path));
  document.getElementById("menu").classList.remove("open");
  window.scrollTo(0,0);
}
window.addEventListener("hashchange", router);
document.getElementById("burger").onclick = () => document.getElementById("menu").classList.toggle("open");

/* ------------------------------------------------ home */
async function home(){
  $app.innerHTML = `
  <section class="hero"><div class="in">
    <h1>${esc(t("heroTitle"))}</h1>
    <p>${esc(t("heroSub"))}</p>
    <div class="btns">
      <a class="btn accent" href="#/register">${esc(t("btnReportMissing"))}</a>
      <a class="btn ghost" href="#/report">${esc(t("btnSawSomeone"))}</a>
    </div>
  </div></section>
  <div class="stats" id="stats"></div>
  <div class="wrap">
    <h2 class="section-title">${esc(t("howItWorks"))}</h2>
    <div class="grid">
      <div class="card"><div class="num">1</div><h3>${esc(t("step1Title"))}</h3><p>${esc(t("step1Text"))}</p></div>
      <div class="card"><div class="num">2</div><h3>${esc(t("step2Title"))}</h3><p>${esc(t("step2Text"))}</p></div>
      <div class="card"><div class="num">3</div><h3>${esc(t("step3Title"))}</h3><p>${esc(t("step3Text"))}</p></div>
      <div class="card"><div class="num">4</div><h3>${esc(t("step4Title"))}</h3><p>${esc(t("step4Text"))}</p></div>
    </div>
    <div class="notice" style="margin-top:28px"><strong>${esc(t("privacyTitle"))}</strong> ${esc(t("privacyBody"))}</div>
  </div>`;
  try{
    const s = await api("/stats");
    document.getElementById("stats").innerHTML =
      `<div class="stat"><b>${s.cases}</b><span>${esc(t("statCases"))}</span></div>
       <div class="stat"><b>${s.sightings}</b><span>${esc(t("statSightings"))}</span></div>
       <div class="stat"><b>${s.verified}</b><span>${esc(t("statVerified"))}</span></div>`;
  }catch(e){}
}

/* ------------------------------------------------ shared form helpers */
function photoField(){
  return `<label>${esc(t("photoLabel"))}<small>${esc(t("photoHint"))}</small>
    <div class="drop"><input type="file" name="photo" id="photo" accept="image/*,.jpg,.jpeg,.png,.webp,.bmp,.gif,.tiff,.tif,.jfif,.avif,.heic,.heif,.ico" required>
    <img id="preview" alt="" hidden></div></label>`;
}
function wirePreview(){
  document.getElementById("photo").onchange = e => {
    const f = e.target.files[0], p = document.getElementById("preview");
    if (f){ p.src = URL.createObjectURL(f); p.hidden = false; }
  };
}
function submitForm(form, endpoint, onDone){
  form.onsubmit = async e => {
    e.preventDefault();
    const btn = form.querySelector("button[type=submit]"), er = form.querySelector(".error");
    er.textContent = ""; btn.disabled = true; const old = btn.textContent; btn.textContent = t("analyzingBtn");
    try { onDone(await api(endpoint, {method:"POST", body:new FormData(form)})); }
    catch(ex){ er.textContent = ex.message; btn.disabled = false; btn.textContent = old; }
  };
}

function showReportModal(title, idLabel, idValue, message, extraLinkHtml = ""){
  const m = document.createElement("div");
  m.className = "modal";
  m.innerHTML = `<div class="box" style="max-width:440px;text-align:center">
    <h2 style="color:var(--ok);margin-bottom:8px">${esc(title)}</h2>
    <p style="margin:0 0 12px">${esc(message)}</p>
    <div class="success" style="margin:12px 0">
      <div style="font-size:.85rem;color:var(--muted)">${esc(idLabel)}</div>
      <div class="big">${esc(idValue)}</div>
    </div>
    <div class="actions">
      ${extraLinkHtml}
      <button class="btn small" id="ok-modal">${esc(t("okBtn"))}</button>
    </div>
  </div>`;
  document.body.appendChild(m);
  const close = () => m.remove();
  m.onclick = e => { if (e.target === m) close(); };
  m.querySelector("#ok-modal").onclick = close;
  m.querySelectorAll("a").forEach(a => a.onclick = close);
}

function waDigits(phone){
  const digits = String(phone || "").replace(/\D/g, "");
  if (!digits) return "";
  if (digits.length === 10) return "91" + digits;
  if (digits.length === 11 && digits.startsWith("0")) return "91" + digits.slice(1);
  return digits;
}

function openAlertModal({ title, submitLabel, contactName, phone, email, preferredLang = "en", templates, onSend }){
  const existing = document.getElementById("alert-compose-modal");
  if (existing) existing.remove();
  const digits = waDigits(phone);
  const pref = preferredLang === "hi" ? "hi" : "en";
  const prefLabel = pref === "hi" ? "हिंदी (Hindi)" : "English";
  const defaultMessage = templates[pref] || templates.en;

  const m = document.createElement("div");
  m.id = "alert-compose-modal";
  m.className = "modal";
  m.innerHTML = `<div class="box" style="max-width:560px">
    <h2 style="margin-bottom:8px">${esc(title)}</h2>
    <div class="facts" style="margin-bottom:8px">
      <strong>To:</strong> ${esc(contactName || "Family")}
      ${phone ? ` · <strong>WhatsApp / Phone:</strong> ${esc(phone)}` : ""}
      ${email ? ` · <strong>Email:</strong> ${esc(email)}` : ""}
    </div>
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px">
      <span class="pill ${pref === "hi" ? "Verified" : "Active"}">🌐 ${esc(t("modalPrefLangBadge"))} ${esc(prefLabel)}</span>
      <div style="display:flex;gap:6px">
        <button type="button" class="btn ghost small" id="tpl-en">${esc(t("modalSwitchEn"))}</button>
        <button type="button" class="btn ghost small" id="tpl-hi">${esc(t("modalSwitchHi"))}</button>
      </div>
    </div>
    <label>${esc(t("modalMsgLabel"))}
      <textarea id="custom-alert-msg" rows="5" maxlength="800" style="margin-top:4px">${esc(defaultMessage)}</textarea>
    </label>
    <div class="notice" style="margin-top:10px;font-size:.84rem">${esc(t("modalHelper"))}</div>
    <div class="error" id="alert-modal-err" style="margin-top:8px"></div>
    <div class="actions" style="justify-content:flex-end;margin-top:14px">
      <button class="btn ghost small" type="button" id="cancel-alert-modal">${esc(t("modalCancelBtn"))}</button>
      ${digits ? `<a class="btn ghost small" id="wa-direct-link" target="_blank" rel="noopener noreferrer">${esc(t("modalOpenWaBtn"))}</a>` : ""}
      <button class="btn ok small" type="button" id="send-alert-modal">${esc(submitLabel)}</button>
    </div>
  </div>`;
  document.body.appendChild(m);

  const ta = m.querySelector("#custom-alert-msg");
  const waLink = m.querySelector("#wa-direct-link");
  const sendBtn = m.querySelector("#send-alert-modal");
  const errEl = m.querySelector("#alert-modal-err");
  const close = () => m.remove();

  const updateWaHref = () => {
    if (waLink && digits) {
      waLink.href = `https://wa.me/${digits}?text=${encodeURIComponent(ta.value.trim())}`;
    }
  };
  updateWaHref();
  ta.addEventListener("input", updateWaHref);

  m.querySelector("#tpl-en").onclick = () => { ta.value = templates.en; updateWaHref(); };
  m.querySelector("#tpl-hi").onclick = () => { ta.value = templates.hi; updateWaHref(); };

  m.onclick = e => { if (e.target === m) close(); };
  m.querySelector("#cancel-alert-modal").onclick = close;

  sendBtn.onclick = async () => {
    const msg = ta.value.trim();
    if (!msg) { errEl.textContent = t("modalEmptyMsg"); return; }
    errEl.textContent = "";
    sendBtn.disabled = true;
    const oldText = sendBtn.textContent;
    sendBtn.textContent = t("sendingText");
    try {
      await onSend(msg);
      close();
    } catch (ex) {
      errEl.textContent = ex.message || "Failed to send alert";
      sendBtn.disabled = false;
      sendBtn.textContent = oldText;
    }
  };
}

function wireLocationBtn(btnId, inputSelector, latId, lngId, statusId){
  const btn = document.getElementById(btnId);
  if (!btn) return;
  btn.onclick = () => {
    if (!navigator.geolocation) { toast(t("gpsUnsupported")); return; }
    const oldText = btn.textContent;
    btn.disabled = true;
    btn.textContent = t("gpsLocating");
    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        const lat = pos.coords.latitude.toFixed(6);
        const lng = pos.coords.longitude.toFixed(6);
        const latEl = document.getElementById(latId);
        const lngEl = document.getElementById(lngId);
        if (latEl) latEl.value = lat;
        if (lngEl) lngEl.value = lng;
        const inp = document.querySelector(inputSelector);
        let label = `${lat}, ${lng}`;
        try {
          const resp = await fetch(`https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat=${lat}&lon=${lng}&accept-language=${lang}`);
          if (resp.ok) {
            const j = await resp.json();
            if (j.display_name) label = j.display_name;
          }
        } catch(e) {}
        if (inp) inp.value = label;
        const stEl = document.getElementById(statusId);
        if (stEl) stEl.textContent = `${t("gpsSavedPrefix")} ${lat}, ${lng}`;
        btn.disabled = false;
        btn.textContent = oldText;
      },
      () => {
        toast(t("gpsDenied"));
        btn.disabled = false;
        btn.textContent = oldText;
      },
      { enableHighAccuracy: true, timeout: 10000 }
    );
  };
}

/* ------------------------------------------------ register missing */
function registerPage(){
  $app.innerHTML = `<div class="wrap narrow"><h1>${esc(t("regTitle"))}</h1>
  <p>${esc(t("regSub"))}</p>
  <div class="notice" style="margin-bottom:14px">${esc(t("caseIdLabel"))} <strong id="preview-id">${esc(t("assigningId"))}</strong></div>
  <form class="card" id="f">
    <input type="hidden" name="latitude" id="reg-lat">
    <input type="hidden" name="longitude" id="reg-lng">
    <div class="row"><label>${esc(t("fullName"))}<input name="name" required maxlength="100"></label>
      <label>${esc(t("gender"))}<select name="gender"><option value="">${esc(t("selectOpt"))}</option><option value="Female">${esc(t("female"))}</option><option value="Male">${esc(t("male"))}</option><option value="Other">${esc(t("other"))}</option></select></label></div>
    <div class="row">
      <label>${esc(t("dateMissingQuestion"))}<input name="date_missing" id="reg-date-missing" type="date"></label>
      <label>${esc(t("ageWhenMissing"))}<input name="age" id="reg-age-missing" type="number" min="0" max="120"></label>
    </div>
    <div class="row">
      <label>${esc(t("currentAgeLabel"))}<input name="current_age" id="reg-current-age" type="number" min="0" max="130"><small>${esc(t("currentAgeHint"))}</small></label>
      <div style="display:flex;align-items:center">
        <div id="age-prog-hint" class="notice" style="width:100%;display:none;font-size:.86rem"></div>
      </div>
    </div>
    <label>${esc(t("lastSeen"))}
      <div class="loc-row">
        <input name="last_seen_location" id="reg-loc" placeholder="${esc(t("lastSeenPh"))}">
        <button type="button" class="btn ghost small" id="reg-gps-btn">${esc(t("useGpsBtn"))}</button>
      </div>
      <small id="reg-gps-status"></small>
    </label>
    <label>${esc(t("marks"))}<textarea name="marks" rows="2" maxlength="500"></textarea></label>
    ${photoField()}
    <label style="display:flex;align-items:center;gap:8px;font-weight:500;cursor:pointer;margin-top:4px">
      <input type="checkbox" name="is_sketch" value="1" style="width:auto">
      <span>${esc(t("sketchCheckLabel"))}</span>
    </label>
    <small style="display:block;color:var(--muted);margin-bottom:8px">${esc(t("sketchAutoHint"))}</small>
    <h3 style="margin:6px 0 0">${esc(t("contactHeading"))}</h3>
    <div class="notice">${esc(t("contactNotice"))}</div>
    <div class="row"><label>${esc(t("yourName"))}<input name="contact_name"></label>
      <label>${esc(t("phoneStar"))}<input name="contact_phone" placeholder="+91 98765 43210"></label></div>
    <div class="row">
      <label>${esc(t("email"))}<input name="contact_email" type="email"></label>
      <label>${esc(t("alertLangLabel"))}
        <select name="preferred_language" id="pref-lang">
          <option value="en" ${lang === "en" ? "selected" : ""}>English</option>
          <option value="hi" ${lang === "hi" ? "selected" : ""}>हिंदी (Hindi)</option>
        </select>
        <small>${esc(t("alertLangHint"))}</small>
      </label>
    </div>
    <div class="error"></div>
    <button class="btn accent" type="submit">${esc(t("regSubmit"))}</button>
  </form></div>`;
  api("/next-ids").then(r => {
    const el = document.getElementById("preview-id");
    if (el) el.textContent = r.case_id;
  }).catch(() => {});
  wirePreview();
  wireLocationBtn("reg-gps-btn", "#reg-loc", "reg-lat", "reg-lng", "reg-gps-status");

  const dateMissingEl = document.getElementById("reg-date-missing");
  const ageMissingEl = document.getElementById("reg-age-missing");
  const curAgeEl = document.getElementById("reg-current-age");
  const hintEl = document.getElementById("age-prog-hint");
  let curAgeEditedManually = false;

  const updateAgeFeedback = (fromAutoSource) => {
    let yrs = null;
    if (dateMissingEl && dateMissingEl.value) {
      const dm = new Date(dateMissingEl.value + "T00:00:00");
      if (!isNaN(dm.getTime())) {
        const diff = (Date.now() - dm.getTime()) / (365.2425 * 86400 * 1000);
        if (diff >= 0) yrs = Number(diff.toFixed(1));
      }
    }
    const baseAge = ageMissingEl && ageMissingEl.value !== "" ? Number(ageMissingEl.value) : null;
    if (fromAutoSource && !curAgeEditedManually && yrs !== null && baseAge !== null && !isNaN(baseAge)) {
      curAgeEl.value = String(Math.min(130, Math.round(baseAge + yrs)));
    }
    if (yrs === null && baseAge !== null && curAgeEl && curAgeEl.value !== "") {
      const ca = Number(curAgeEl.value);
      if (!isNaN(ca) && ca >= baseAge) yrs = Number((ca - baseAge).toFixed(1));
    }
    if (!hintEl) return;
    if (yrs !== null && yrs > 5) {
      hintEl.style.display = "block";
      hintEl.style.borderLeftColor = "var(--accent)";
      hintEl.innerHTML = `<strong>${esc(t("yearsMissingPrefix"))} ${yrs} ${esc(t("yearsSuffix"))}</strong><br>${esc(t("ageProgActiveNote"))}`;
    } else if (yrs !== null) {
      hintEl.style.display = "block";
      hintEl.style.borderLeftColor = "var(--line)";
      hintEl.innerHTML = `<strong>${esc(t("yearsMissingPrefix"))} ${yrs} ${esc(t("yearsSuffix"))}</strong><br>${esc(t("ageProgSkipNote"))}`;
    } else {
      hintEl.style.display = "none";
    }
  };
  if (dateMissingEl) dateMissingEl.addEventListener("change", () => updateAgeFeedback(true));
  if (ageMissingEl) ageMissingEl.addEventListener("input", () => updateAgeFeedback(true));
  if (curAgeEl) curAgeEl.addEventListener("input", () => {
    curAgeEditedManually = curAgeEl.value.trim() !== "";
    updateAgeFeedback(false);
  });

  const formEl = document.getElementById("f");
  let draftCase = null;
  formEl.addEventListener("submit", () => {
    const fd = new FormData(formEl);
    const prevEl = document.getElementById("preview");
    draftCase = {
      name: fd.get("name"),
      age: fd.get("age"),
      current_age: fd.get("current_age"),
      gender: fd.get("gender"),
      date_missing: fd.get("date_missing"),
      last_seen_location: fd.get("last_seen_location"),
      marks: fd.get("marks"),
      is_sketch: fd.get("is_sketch") === "1",
      preferred_language: fd.get("preferred_language") || lang,
      photoSrc: (prevEl && prevEl.src) ? prevEl.src : "",
    };
  }, true);

  submitForm(formEl, "/cases", r => {
    if (r.poster_token) {
      try {
        const saved = JSON.parse(localStorage.getItem("mpis_poster_tokens") || "{}");
        saved[r.case_id] = r.poster_token;
        localStorage.setItem("mpis_poster_tokens", JSON.stringify(saved));
      } catch(e) {}
    }
    const posterData = {
      ...(draftCase || {}),
      code: r.case_id,
      case_id: r.case_id,
      is_sketch: Boolean(r.is_sketch || (draftCase && draftCase.is_sketch)),
      photoSrc: (draftCase && draftCase.photoSrc) || r.photo_url || "",
      fallbackPhotoUrl: r.photo_url || "",
    };
    const pLang = posterData.preferred_language || lang;
    const emailNotice = r.registration_email_status === "sent" && r.registration_email_to
      ? `<div class="notice" style="margin:12px 0">${esc(t("regEmailSentBanner"))} <strong>${esc(r.registration_email_to)}</strong></div>`
      : "";
    $app.innerHTML = `<div class="wrap narrow"><div class="success"><p>${esc(t("regSuccessTitle"))}</p>
      <div class="big">${esc(t("caseIdLabel"))} ${esc(r.case_id)}</div>
      <p>${esc(t("regSuccessText"))} <a href="#/track?id=${encodeURIComponent(r.case_id)}">${esc(t("trackCaseBtn"))}</a></p>
      ${emailNotice}
      <div class="notice" style="margin:12px 0">
        <strong>${esc(t("regNextStepsTitle"))}</strong>
        <ol style="margin:6px 0 0;padding-left:20px">
          <li>${esc(t("regNextStep1"))}</li>
          <li>${esc(t("regNextStep2"))}</li>
          <li>${esc(t("regNextStep3"))}</li>
        </ol>
      </div>
      <div class="actions" style="justify-content:flex-start;margin-top:14px">
        <button class="btn small" type="button" id="open-poster-page">${esc(t("posterBtn"))}</button>
      </div>
    </div></div>`;
    document.getElementById("open-poster-page").onclick = () => openPosterModal(posterData, pLang);
    showReportModal(
      t("regSuccessTitle"),
      t("regSuccessModalLabel"),
      r.case_id,
      r.registration_email_status === "sent" && r.registration_email_to
        ? `${t("regSuccessModalBody")} ${t("regEmailSentBanner")} ${r.registration_email_to}`
        : t("regSuccessModalBody"),
      `<button class="btn ok small" type="button" id="modal-poster-btn">${esc(t("posterBtn"))}</button><a class="btn ghost small" href="#/track?id=${encodeURIComponent(r.case_id)}">${esc(t("trackCaseBtn"))}</a>`
    );
    const mpBtn = document.getElementById("modal-poster-btn");
    if (mpBtn) mpBtn.onclick = () => openPosterModal(posterData, pLang);
  });
}

/* ------------------------------------------------ report sighting */
function reportPage(params){
  const refCase = params && params.get ? (params.get("case") || "") : "";
  $app.innerHTML = `<div class="wrap narrow"><h1>${esc(t("sightTitle"))}</h1>
  <p>${esc(t("sightSub"))}</p>
  ${refCase ? `<div class="notice" style="margin-bottom:14px;border-left-color:var(--accent)">${esc(t("qrCaseBanner"))} <strong>${esc(refCase)}</strong></div>` : ""}
  <div class="notice" style="margin-bottom:14px">${esc(t("sightIdLabel"))} <strong id="preview-id">${esc(t("assigningId"))}</strong></div>
  <form class="card" id="f">
    <input type="hidden" name="report_language" value="${esc(lang)}">
    <input type="hidden" name="latitude" id="sg-lat">
    <input type="hidden" name="longitude" id="sg-lng">
    ${photoField()}
    <label style="display:flex;align-items:center;gap:8px;font-weight:500;cursor:pointer;margin-top:4px">
      <input type="checkbox" name="is_sketch" value="1" style="width:auto">
      <span>${esc(t("sketchCheckLabel"))}</span>
    </label>
    <small style="display:block;color:var(--muted);margin-bottom:8px">${esc(t("sketchAutoHint"))}</small>
    <label>${esc(t("whereSeen"))}
      <div class="loc-row">
        <input name="location" id="sg-loc" required placeholder="${esc(t("whereSeenPh"))}">
        <button type="button" class="btn ghost small" id="sg-gps-btn">${esc(t("useGpsBtn"))}</button>
      </div>
      <small id="sg-gps-status"></small>
    </label>
    <label>${esc(t("detailsLabel"))}<textarea name="description" rows="3" maxlength="800" placeholder="${esc(t("detailsPh"))}">${refCase ? `Sighting in response to poster ${esc(refCase)}: ` : ""}</textarea></label>
    <div class="row"><label>${esc(t("reporterName"))}<input name="reporter_name"></label>
      <label>${esc(t("reporterContact"))}<input name="reporter_contact"></label></div>
    <div class="notice">${esc(t("emergencyNotice"))}</div>
    <div class="error"></div>
    <button class="btn accent" type="submit">${esc(t("sightSubmit"))}</button>
  </form></div>`;
  api("/next-ids").then(r => {
    const el = document.getElementById("preview-id");
    if (el) el.textContent = r.sighting_id;
  }).catch(() => {});
  wirePreview();
  wireLocationBtn("sg-gps-btn", "#sg-loc", "sg-lat", "sg-lng", "sg-gps-status");
  submitForm(document.getElementById("f"), "/sightings", r => {
    $app.innerHTML = `<div class="wrap narrow"><div class="success"><p>${esc(t("regSuccessTitle"))}</p>
      <div class="big">${esc(t("sightIdLabel"))} ${esc(r.sighting_id)}</div>
      <p>${esc(r.message)}</p></div></div>`;
    showReportModal(
      t("regSuccessTitle"),
      t("sightModalLabel"),
      r.sighting_id,
      r.message
    );
  });
}

/* ------------------------------------------------ track */
function trackPage(params){
  const initialId = params && params.get ? (params.get("id") || "") : "";
  $app.innerHTML = `<div class="wrap narrow"><h1>${esc(t("trackTitle"))}</h1>
  <form class="card" id="f">
    <label>${esc(t("trackIdLabel"))}<input id="cid" type="text" required value="${esc(initialId)}" placeholder="e.g. MP-2026-0001"></label>
    <div class="error"></div>
    <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap">
      <button class="btn" type="submit">${esc(t("trackCheck"))}</button>
      <label style="display:inline-flex;align-items:center;gap:6px;font-weight:500;cursor:pointer;width:auto">
        <input type="checkbox" id="auto-refresh" style="width:auto"> ${esc(t("autoRefreshLabel"))}
      </label>
    </div>
    <div id="out"></div>
  </form></div>`;

  const fetchStatus = async () => {
    const out = document.getElementById("out"), er = document.querySelector("#f .error");
    const cid = document.getElementById("cid").value.trim();
    if (!cid) return;
    er.textContent = "";
    try{
      const r = await api(`/cases/${encodeURIComponent(cid)}/status`);
      const st = r.stages || {};
      const steps = [
        [1, t("stepReg"), !!st.registered],
        [2, t("stepAi"), !!st.scanning],
        [3, t("stepReview"), !!st.under_review],
        [4, t("stepVerified"), !!st.resolved],
      ];
      const tl = r.timeline || [];
      let statusSummaryHtml = "";
      if (r.is_verified) {
        const ch = r.contact_hint || {};
        const ad = r.alert_dispatched || {};
        const channelsText = (ad.channels && ad.channels.length) ? ad.channels.join(", ") : "WhatsApp / Email";
        statusSummaryHtml = `<div class="success" style="margin:14px 0">
          <strong>✓ ${esc(t("trackVerifiedTitle"))}</strong>
          <p style="margin:6px 0 8px">${esc(t("trackVerifiedMsg"))}</p>
          <div class="facts" style="color:var(--ink)">
            ${ch.email_masked ? `<div><strong>${esc(t("trackSentToEmail"))}</strong> ${esc(ch.email_masked)}</div>` : ""}
            ${ch.phone_masked ? `<div><strong>${esc(t("trackSentToPhone"))}</strong> ${esc(ch.phone_masked)}</div>` : ""}
            <div><strong>${esc(t("trackSentChannels"))}</strong> ${esc(channelsText)}${ad.last_sent_at ? ` · <small>${esc(ad.last_sent_at)}</small>` : ""}</div>
          </div>
        </div>`;
      } else if (r.is_closed) {
        statusSummaryHtml = `<div class="notice" style="margin:14px 0">
          <strong>${esc(t("trackClosedTitle"))}</strong>
          <p style="margin:6px 0 0">${esc(t("trackClosedMsg"))}</p>
        </div>`;
      } else if (r.status === "Probable Match Found") {
        statusSummaryHtml = `<div class="notice" style="margin:14px 0;border-left-color:var(--accent);background:rgba(232,116,59,.10)">
          <strong>${esc(t("trackUnderReviewTitle"))}</strong>
          <p style="margin:6px 0 0">${esc(t("trackUnderReviewMsg"))}</p>
        </div>`;
      } else {
        statusSummaryHtml = `<div class="notice" style="margin:14px 0">
          <strong>${esc(t("trackOngoingTitle"))}</strong>
          <p style="margin:6px 0 0">${esc(t("trackOngoingMsg"))}</p>
        </div>`;
      }

      let savedToken = "";
      try { savedToken = (JSON.parse(localStorage.getItem("mpis_poster_tokens") || "{}"))[r.id] || ""; } catch(e) {}

      const ongoingPosterHtml = r.is_ongoing ? `
        <div class="card" style="margin:16px 0;background:var(--bg);box-shadow:none">
          <h3 style="margin-bottom:6px">${esc(t("ongoingPosterTitle"))}</h3>
          <p style="margin:0 0 10px;font-size:.92rem;color:var(--muted)">${esc(t("ongoingPosterDesc"))}</p>
          ${savedToken ? "" : `<label style="margin-bottom:8px">${esc(t("posterVerifyLabel"))}<input type="text" id="poster-verify-input" placeholder="${esc(t("posterVerifyPh"))}"></label>`}
          <div class="error" id="poster-unlock-err" style="font-size:.86rem"></div>
          <button type="button" class="btn ok small" id="track-poster-btn">${esc(t("posterCreateBtn"))}</button>
        </div>` : "";

      out.innerHTML = `
        <div style="margin-top:16px;padding-top:16px;border-top:1px solid var(--line)">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
            <div>${esc(t("trackResultPrefix"))} <strong>${esc(r.id)}</strong> ${esc(t("trackIs"))} <span class="pill ${esc(r.status)}">${esc(r.status)}</span></div>
            <button type="button" class="btn ghost small" id="refresh-live">${esc(t("refreshStatusBtn"))}</button>
          </div>
          <small style="color:var(--muted)">${esc(t("trackLastUpdated"))} ${esc(r.updated_at)}</small>
          ${statusSummaryHtml}
          <div class="stepper">
            ${steps.map(([num, label, done]) => `
              <div class="step-item ${done ? "done" : ""}">
                <div class="step-dot">${done ? "✓" : num}</div>
                <div>${esc(label)}</div>
              </div>
            `).join("")}
          </div>
          ${ongoingPosterHtml}
          <h3 style="margin:14px 0 8px">${esc(t("liveTimelineHeading"))}</h3>
          ${tl.length ? `<ul class="timeline">${tl.map(h => {
            const label = lang === "hi" ? (h.label_hi || h.label_en) : h.label_en;
            return `<li>${esc(label)}<small>${esc(h.created_at)}</small></li>`;
          }).join("")}</ul>` : ""}
          <div class="notice" style="margin-top:12px;font-size:.84rem">${esc(t("privacyTimelineNote"))}</div>
        </div>`;
      const refBtn = document.getElementById("refresh-live");
      if (refBtn) refBtn.onclick = fetchStatus;
      const posterBtnEl = document.getElementById("track-poster-btn");
      if (posterBtnEl) {
        posterBtnEl.onclick = async () => {
          const vErr = document.getElementById("poster-unlock-err");
          const vInp = document.getElementById("poster-verify-input");
          const verifyVal = vInp ? vInp.value.trim() : "";
          vErr.textContent = "";
          if (!savedToken && !verifyVal) {
            vErr.textContent = t("posterVerifyLabel");
            return;
          }
          posterBtnEl.disabled = true;
          try {
            const pdata = await postJSON(`/cases/${encodeURIComponent(r.id)}/poster-data`, { token: savedToken, verify: verifyVal });
            openPosterModal({ ...pdata, photoSrc: pdata.photo_url, is_sketch: Boolean(pdata.is_sketch) }, pdata.preferred_language || lang);
          } catch (ex) {
            vErr.textContent = ex.message;
          }
          posterBtnEl.disabled = false;
        };
      }
    }catch(ex){ out.innerHTML = ""; er.textContent = ex.message; }
  };

  document.getElementById("f").onsubmit = async e => { e.preventDefault(); await fetchStatus(); };
  document.getElementById("auto-refresh").onchange = e => {
    if (liveTrackTimer) { clearInterval(liveTrackTimer); liveTrackTimer = null; }
    if (e.target.checked) {
      fetchStatus();
      liveTrackTimer = setInterval(fetchStatus, 15000);
    }
  };
  if (initialId) fetchStatus();
}

/* ------------------------------------------------ admin */
async function adminPage(){
  const me = await api("/me");
  if (!me.user) return loginView();
  dashboard(me.user);
}
function loginView(){
  $app.innerHTML = `<div class="wrap narrow"><h1>${esc(t("adminLoginTitle"))}</h1>
  <form class="card" id="f"><label>${esc(t("username"))}<input name="u" autocomplete="username" required></label>
  <label>${esc(t("password"))}<input name="p" type="password" autocomplete="current-password" required></label>
  <div class="error"></div><button class="btn" type="submit">${esc(t("loginBtn"))}</button></form></div>`;
  document.getElementById("f").onsubmit = async e => {
    e.preventDefault(); const er = e.target.querySelector(".error"); er.textContent = "";
    try{ await postJSON("/login", {username:e.target.u.value, password:e.target.p.value}); adminPage(); }
    catch(ex){ er.textContent = ex.message; }
  };
}

let tab = "matches", currentUser = "";
async function dashboard(user){
  currentUser = user;
  const tabs = [["matches", t("tabMatches")], ["cases", t("tabCases")], ["sightings", t("tabSightings")], ["alerts", t("tabAlerts")]];
  $app.innerHTML = `<div class="wrap">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">
      <h1>${esc(t("dashboardTitle"))}</h1><div>${esc(t("signedInAs"))} <strong>${esc(user)}</strong> <button class="btn ghost small" id="out">${esc(t("logoutBtn"))}</button></div></div>
    <div id="alert-banner"></div>
    <div id="ov" class="grid" style="margin-bottom:22px"></div>
    <div class="tabs">${tabs.map(([k,l]) => `<button data-t="${k}" class="${k===tab?"on":""}">${esc(l)}</button>`).join("")}</div>
    <div id="pane"></div></div>`;
  document.getElementById("out").onclick = async () => { await postJSON("/logout"); loginView(); };
  document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => { tab = b.dataset.t; dashboard(user); });
  try{
    const o = await api("/admin/overview");
    if (o.pending_matches > 0){
      const ab = document.getElementById("alert-banner");
      const msgText = lang === "hi"
        ? `${o.pending_matches} संभावित चेहरे का मिलान एडमिन सत्यापन की प्रतीक्षा में है।`
        : `${o.pending_matches} probable face ${o.pending_matches===1?"match":"matches"} detected and awaiting admin verification.`;
      ab.innerHTML = `<div class="notice" style="margin-bottom:18px;border-left-color:var(--accent);background:rgba(232,116,59,.12);display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
        <div><strong>${esc(t("matchAlertPrefix"))}</strong> ${esc(msgText)}</div>
        ${tab !== "matches" ? `<button class="btn accent small" id="go-matches">${esc(t("reviewMatchesBtn"))}</button>` : ""}
      </div>`;
      const gm = document.getElementById("go-matches");
      if (gm) gm.onclick = () => { tab = "matches"; dashboard(user); };
      const abtn = document.querySelector('.tabs button[data-t="alerts"]');
      if (abtn) abtn.textContent = `${t("tabAlerts")} (${o.pending_matches})`;
    }
    document.getElementById("ov").innerHTML =
      `<div class="stat"><b>${o.pending_matches}</b><span>${esc(t("ovPending"))}</span></div>
       <div class="stat"><b>${Object.values(o.by_status).reduce((a,b)=>a+b,0)}</b><span>${esc(t("ovTotal"))}</span></div>
       <div class="stat"><b>${o.by_status["Active"]}</b><span>${esc(t("ovActive"))}</span></div>
       <div class="stat"><b>${o.sightings}</b><span>${esc(t("ovSightings"))}</span></div>`;
  }catch(e){ if (e.status===401) return loginView(); }
  ({matches:matchesPane, cases:casesPane, sightings:sightingsPane, alerts:alertsPane})[tab](document.getElementById("pane"));
}

function matchViaBadge(via){
  const map = {
    direct: ["Active", t("viaDirect")],
    age_progressed: ["Probable", t("viaAged")],
    sketch: ["Verified", t("viaSketch")],
    sketch_aged: ["Verified", t("viaSketchAged")],
  };
  const [cls, txt] = map[via] || ["Active", t("viaDirect")];
  return `<span class="pill ${cls}">${esc(txt)}</span>`;
}

async function matchesPane(p){
  p.innerHTML = `<div class="toolbar"><select id="ms"><option value="pending">${esc(t("optPending"))}</option>
    <option value="verified">${esc(t("optVerified"))}</option><option value="rejected">${esc(t("optRejected"))}</option></select></div><div id="list"></div>`;
  const sel = document.getElementById("ms");
  const load = async () => {
    const list = document.getElementById("list"), rows = await api("/admin/matches?status="+sel.value);
    if (!rows.length){ list.innerHTML = `<div class="empty">No ${sel.value} matches.</div>`; return; }
    list.innerHTML = rows.map(m => {
      const lvl = m.score >= 75 ? "hi" : m.score >= 50 ? "mid" : "lo";
      const prefBadge = m.preferred_language === "hi" ? `<span class="pill Verified">हिंदी अलर्ट</span>` : `<span class="pill Active">EN Alert</span>`;
      return `<div class="card" style="margin-bottom:16px"><div class="match">
        <div>
          <div class="img-wrap" data-zoom="${img(m.case_photo)}" data-cap="${esc(m.case_code || "#"+m.case_id)} · ${esc(m.name)}">
            <img src="${img(m.case_photo)}" alt="Missing person">
            <span class="enlarge-hint">${esc(t("enlargeHint"))}</span>
          </div>
          <div class="facts" style="margin-top:8px"><strong>${esc(m.case_code || "#"+m.case_id)}: ${esc(m.name)}</strong> ${prefBadge} ${m.case_is_sketch ? `<span class="pill pending">Sketch</span>` : ""}<br>
            ${m.age ?? "?"}${m.current_age != null && m.current_age !== m.age ? ` → Now ~${m.current_age}` : ""} yrs · ${esc(m.gender||"-")}${m.years_missing != null ? ` · Missing ${m.years_missing} yrs` : ""}<br>Last seen: ${esc(m.last_seen_location||"-")}</div>
        </div>
        <div class="score ${lvl}"><b>${m.score}%</b>match<br><span class="pill ${m.status}">${m.status}</span><div style="margin-top:6px">${matchViaBadge(m.matched_via)}</div></div>
        <div>
          <div class="img-wrap" data-zoom="${img(m.sighting_photo)}" data-cap="${esc(m.sighting_code || "#"+m.sighting_id)} · ${esc(m.sighting_location)}">
            <img src="${img(m.sighting_photo)}" alt="Sighting">
            <span class="enlarge-hint">${esc(t("enlargeHint"))}</span>
          </div>
          <div class="facts" style="margin-top:8px"><strong>${esc(m.sighting_code || "#"+m.sighting_id)}</strong> ${m.sighting_is_sketch ? `<span class="pill pending">Sketch</span>` : ""}<br>
            ${esc(m.sighting_location)}<br>${esc(m.description||"")}<br>${esc(m.seen_at)}</div>
        </div></div>
        ${m.status==="pending" ? `<div class="actions"><button class="btn ok small" data-a="verify" data-id="${m.id}">${esc(t("verifyNotifyBtn"))}</button>
          <button class="btn bad small" data-a="reject" data-id="${m.id}">${esc(t("rejectBtn"))}</button>
          <a class="btn ghost small" href="#/admin/report/${m.id}">${esc(t("viewReportBtn"))}</a></div>`
          : `<p class="facts" style="text-align:center">Reviewed by ${esc(m.reviewed_by)} on ${esc(m.reviewed_at)} · <a href="#/admin/report/${m.id}">${esc(t("viewReportBtn"))}</a></p>`}
      </div>`;}).join("");
    const rowMap = Object.fromEntries(rows.map(r => [String(r.id), r]));
    list.querySelectorAll("[data-a]").forEach(b => b.onclick = async () => {
      const m = rowMap[b.dataset.id];
      if (b.dataset.a === "verify") {
        const templates = buildAlertTemplates({
          contactName: m && m.contact_name,
          personName: m && m.name,
          caseCode: (m && (m.case_code || "#" + m.case_id)) || "Case",
          loc: m && (m.sighting_location || m.last_seen_location),
        });
        openAlertModal({
          title: t("modalVerifyTitle"),
          submitLabel: t("modalVerifyBtn"),
          contactName: (m && m.contact_name) || "Family",
          phone: m && m.contact_phone,
          email: m && m.contact_email,
          preferredLang: (m && m.preferred_language) || "en",
          templates,
          onSend: async (msg) => {
            const res = await postJSON(`/admin/matches/${b.dataset.id}/verify`, { message: msg });
            const summary = (res.results || []).map(r => `${r.channel}: ${r.status}`).join(" · ");
            toast(summary ? `Verified (${summary})` : "Verified & alert sent");
            dashboard(currentUser);
          },
        });
        return;
      }
      b.disabled = true;
      try{ await postJSON(`/admin/matches/${b.dataset.id}/${b.dataset.a}`); toast("Done"); dashboard(currentUser); }
      catch(ex){ toast(ex.message); b.disabled = false; }
    });
  };
  sel.onchange = load; load();
}

const CASE_EXPORT_FIELDS = [
  ["code", "Case ID"],
  ["name", "Name"],
  ["age", "Age When Missing"],
  ["current_age", "Current Age"],
  ["years_missing", "Years Missing"],
  ["gender", "Gender"],
  ["date_missing", "Date Missing"],
  ["last_seen_location", "Last Seen Location"],
  ["latitude", "Latitude"],
  ["longitude", "Longitude"],
  ["marks", "Identifying Marks"],
  ["is_sketch", "Sketch Uploaded"],
  ["contact_name", "Contact Name"],
  ["contact_phone", "Contact Phone"],
  ["contact_email", "Contact Email"],
  ["preferred_language", "Alert Language"],
  ["status", "Status"],
  ["created_at", "Registered At"],
  ["updated_at", "Updated At"],
];

const SIGHTING_EXPORT_FIELDS = [
  ["code", "Sighting ID"],
  ["location", "Location"],
  ["latitude", "Latitude"],
  ["longitude", "Longitude"],
  ["description", "Description"],
  ["is_sketch", "Sketch Uploaded"],
  ["reporter_name", "Reporter Name"],
  ["reporter_contact", "Reporter Contact"],
  ["report_language", "Report Language"],
  ["created_at", "Reported At"],
];

function openExportModal({ kind, selectedIds, allIds }){
  const existing = document.getElementById("admin-export-modal");
  if (existing) existing.remove();
  const catalog = kind === "cases" ? CASE_EXPORT_FIELDS : SIGHTING_EXPORT_FIELDS;
  const hasSel = selectedIds.length > 0;
  const m = document.createElement("div");
  m.id = "admin-export-modal";
  m.className = "modal";
  m.innerHTML = `<div class="box" style="max-width:580px">
    <h2 style="margin-bottom:10px">${esc(kind === "cases" ? t("exportModalTitleCases") : t("exportModalTitleSightings"))}</h2>
    <div style="margin-bottom:12px">
      <strong>${esc(t("exportScopeLabel"))}</strong>
      <div class="export-grid" style="grid-template-columns:1fr">
        ${hasSel ? `<label class="export-opt"><input type="radio" name="ex-scope" value="selected" checked> ${esc(t("exportScopeSelected"))} (${selectedIds.length})</label>` : ""}
        <label class="export-opt"><input type="radio" name="ex-scope" value="all" ${hasSel ? "" : "checked"}> ${esc(t("exportScopeAll"))} (${allIds.length})</label>
      </div>
    </div>
    <div style="margin-bottom:12px">
      <strong>${esc(t("exportFormatsLabel"))}</strong>
      <div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:6px">
        <label class="export-opt"><input type="checkbox" class="ex-fmt" value="csv" checked> CSV (Excel)</label>
        <label class="export-opt"><input type="checkbox" class="ex-fmt" value="pdf"> PDF Table</label>
        <label class="export-opt"><input type="checkbox" class="ex-fmt" value="json"> JSON Data</label>
      </div>
    </div>
    <div style="margin-bottom:10px">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <strong>${esc(t("exportFieldsLabel"))}</strong>
        <div style="display:flex;gap:6px">
          <button type="button" class="btn ghost small" id="ex-all-cols">${esc(t("exportAllCols"))}</button>
          <button type="button" class="btn ghost small" id="ex-none-cols">${esc(t("exportNoneCols"))}</button>
        </div>
      </div>
      <div class="export-grid">
        ${catalog.map(([k, lbl]) => `<label class="export-opt"><input type="checkbox" class="ex-col" value="${esc(k)}" checked> ${esc(lbl)}</label>`).join("")}
      </div>
    </div>
    <div class="error" id="ex-err" style="margin-top:6px"></div>
    <div class="actions" style="justify-content:flex-end;margin-top:14px">
      <button type="button" class="btn ghost small" id="ex-cancel">${esc(t("modalCancelBtn"))}</button>
      <button type="button" class="btn ok small" id="ex-go">${esc(t("exportNowBtn"))}</button>
    </div>
  </div>`;
  document.body.appendChild(m);
  const close = () => m.remove();
  m.onclick = e => { if (e.target === m) close(); };
  m.querySelector("#ex-cancel").onclick = close;
  m.querySelector("#ex-all-cols").onclick = () => m.querySelectorAll(".ex-col").forEach(c => c.checked = true);
  m.querySelector("#ex-none-cols").onclick = () => m.querySelectorAll(".ex-col").forEach(c => c.checked = false);

  m.querySelector("#ex-go").onclick = async () => {
    const fields = Array.from(m.querySelectorAll(".ex-col:checked")).map(c => c.value);
    const formats = Array.from(m.querySelectorAll(".ex-fmt:checked")).map(c => c.value);
    const scope = (m.querySelector('input[name="ex-scope"]:checked') || {}).value || "all";
    const errEl = m.querySelector("#ex-err");
    if (!fields.length || !formats.length) { errEl.textContent = t("exportEmptyErr"); return; }
    errEl.textContent = "";
    const goBtn = m.querySelector("#ex-go");
    goBtn.disabled = true;
    const oldTxt = goBtn.textContent;
    goBtn.textContent = "Exporting…";
    try {
      const ids = scope === "selected" ? selectedIds : allIds;
      const res = await fetch(`/api/admin/export/${kind}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ids, fields, formats }),
      });
      if (!res.ok) {
        let msg = `Export failed (HTTP ${res.status})`;
        try { const j = await res.json(); if (j.error) msg = j.error; } catch(e) {}
        throw new Error(msg);
      }
      const blob = await res.blob();
      const disp = res.headers.get("Content-Disposition") || "";
      const match = disp.match(/filename="([^"]+)"/);
      const fname = match ? match[1] : `MPIS_${kind}_Export.${formats.length > 1 ? "zip" : formats[0]}`;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = fname;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      toast(`Downloaded ${fname}`);
      close();
    } catch (ex) {
      errEl.textContent = ex.message;
      goBtn.disabled = false;
      goBtn.textContent = oldTxt;
    }
  };
}

function wireTableSelection(container, exportBtnId, kind, visibleRows){
  const selected = new Set();
  const btn = document.getElementById(exportBtnId);
  const allChk = container.querySelector("#chk-all");
  const rowChks = Array.from(container.querySelectorAll(".row-chk"));
  const syncUi = () => {
    if (allChk) allChk.checked = rowChks.length > 0 && selected.size === rowChks.length;
    if (btn) {
      btn.disabled = visibleRows.length === 0;
      btn.textContent = selected.size > 0 ? `${t("exportBtnAll")} (${selected.size})` : `${t("exportBtnAll")} (${visibleRows.length})`;
    }
  };
  if (allChk) {
    allChk.onchange = () => {
      selected.clear();
      rowChks.forEach(c => {
        c.checked = allChk.checked;
        if (allChk.checked) selected.add(Number(c.dataset.id));
      });
      syncUi();
    };
  }
  rowChks.forEach(c => {
    c.onchange = () => {
      const id = Number(c.dataset.id);
      if (c.checked) selected.add(id); else selected.delete(id);
      syncUi();
    };
  });
  if (btn) {
    btn.onclick = () => openExportModal({
      kind,
      selectedIds: Array.from(selected),
      allIds: visibleRows.map(r => r.id),
    });
  }
  syncUi();
}

async function casesPane(p){
  p.innerHTML = `<div class="toolbar"><input id="q" placeholder="${esc(t("searchCasesPh"))}"><select id="st"><option value="">${esc(t("allStatuses"))}</option>
    ${["Active","Under Investigation","Probable Match Found","Verified","Closed"].map(s=>`<option>${s}</option>`).join("")}</select>
    <button type="button" class="btn small" id="export-cases-btn">${esc(t("exportBtnAll"))}</button></div>
    <div class="tablewrap" id="tb"></div>`;
  const load = async () => {
    const rows = await api(`/admin/cases?q=${encodeURIComponent(q.value)}&status=${encodeURIComponent(st.value)}`);
    const tb = document.getElementById("tb");
    tb.innerHTML = rows.length ? `<table><tr><th style="width:34px"><input type="checkbox" class="chk" id="chk-all" title="Select all"></th><th></th><th>Case ID</th><th>Name</th><th>Age</th><th>Last seen</th><th>Lang</th><th>Status</th><th>Registered</th><th>Report</th></tr>
      ${rows.map(c => `<tr style="cursor:pointer" data-id="${c.id}"><td onclick="event.stopPropagation()"><input type="checkbox" class="chk row-chk" data-id="${c.id}"></td><td onclick="event.stopPropagation()"><img src="${img(c.photo)}" alt="" data-zoom="${img(c.photo)}" data-cap="${esc(c.code || "#"+c.id)} · ${esc(c.name)}"></td><td><strong>${esc(c.code || "#"+c.id)}</strong>${c.is_sketch ? ` <span class="pill Verified" title="Sketch input">Sketch</span>` : ""}</td><td>${esc(c.name)}</td><td>${c.age ?? "-"}${c.current_age != null && c.current_age !== c.age ? ` → ${c.current_age}` : ""}</td>
        <td>${esc(c.last_seen_location||"-")}</td><td><span class="pill">${(c.preferred_language||"en").toUpperCase()}</span></td><td><span class="pill ${esc(c.status)}">${esc(c.status)}</span></td><td>${esc(c.created_at)}</td><td onclick="event.stopPropagation()"><a class="btn small" href="#/admin/case/${c.id}">${esc(t("viewReportBtn"))}</a></td></tr>`).join("")}</table>`
      : `<div class="empty">No cases found.</div>`;
    wireTableSelection(tb, "export-cases-btn", "cases", rows);
    document.querySelectorAll("tr[data-id]").forEach(r => r.onclick = (e) => { if (!e.target.closest("img") && !e.target.closest("input") && !e.target.closest("a")) caseModal(r.dataset.id); });
  };
  const q = document.getElementById("q"), st = document.getElementById("st");
  let timer; q.oninput = () => { clearTimeout(timer); timer = setTimeout(load, 300); }; st.onchange = load; load();
}

async function caseModal(id){
  const {case:c, history} = await api("/admin/cases/"+id);
  const m = document.createElement("div"); m.className = "modal";
  const aiBlocks = [];
  if (c.aged_photo) {
    aiBlocks.push(`<div><div style="font-size:.82rem;font-weight:600;margin-bottom:4px">${esc(t("aiAgedTitle"))} (~${c.aged_target_age ?? c.current_age ?? "?"} yrs)</div><div class="img-wrap" style="width:120px" data-zoom="${img(c.aged_photo)}" data-cap="${esc(c.code || "#"+c.id)} · ${esc(t("aiAgedTitle"))}"><img class="thumb" src="${img(c.aged_photo)}" alt="Aged"><span class="enlarge-hint">🔍</span></div></div>`);
  }
  if (c.reconstructed_photo) {
    aiBlocks.push(`<div><div style="font-size:.82rem;font-weight:600;margin-bottom:4px">${esc(t("aiCaseSketchTitle"))}</div><div class="img-wrap" style="width:120px" data-zoom="${img(c.reconstructed_photo)}" data-cap="${esc(c.code || "#"+c.id)} · ${esc(t("aiCaseSketchTitle"))}"><img class="thumb" src="${img(c.reconstructed_photo)}" alt="Sketch Reconstructed"><span class="enlarge-hint">🔍</span></div></div>`);
  }
  m.innerHTML = `<div class="box"><div style="display:flex;gap:16px"><div class="img-wrap" style="width:140px;flex-shrink:0" data-zoom="${img(c.photo)}" data-cap="${esc(c.code || "#"+c.id)} · ${esc(c.name)}"><img class="thumb" src="${img(c.photo)}" alt=""><span class="enlarge-hint">🔍</span></div>
    <div><h3>${esc(c.code || "#"+c.id)} · ${esc(c.name)}</h3><div class="facts">${c.age ?? "?"} yrs when missing${c.current_age != null ? ` (Est. now: ${c.current_age} yrs)` : ""} · ${esc(c.gender||"-")}<br>Missing since: ${esc(c.date_missing||"-")}${c.years_missing != null ? ` (${c.years_missing} yrs)` : ""}<br>
    Last seen: ${esc(c.last_seen_location||"-")}<br>Marks: ${esc(c.marks||"-")}<br>Sketch input: ${c.is_sketch ? "<strong>Yes</strong>" : "No"} · Alert Lang: <strong>${(c.preferred_language||"en") === "hi" ? "हिंदी (Hindi)" : "English"}</strong><br>Contact: ${esc(c.contact_name||"")} ${esc(c.contact_phone||"")} ${esc(c.contact_email||"")}</div></div></div>
    ${aiBlocks.length ? `<div style="margin-top:14px"><button type="button" class="btn ghost small" id="reveal-ai-btn">📄 View Full AI Report Images (${aiBlocks.length})</button><div id="case-ai-panel" style="display:none;margin-top:10px;padding:10px;border:1px dashed var(--line);border-radius:10px"><div style="font-weight:600;margin-bottom:8px">${esc(t("aiVisualsHeading"))}</div><div style="display:flex;gap:14px;flex-wrap:wrap">${aiBlocks.join("")}</div></div></div>` : ""}
    <label style="margin-top:14px">Status<select id="ns">${["Active","Under Investigation","Probable Match Found","Verified","Closed"].map(s=>`<option ${s===c.status?"selected":""}>${s}</option>`).join("")}</select></label>
    <h3 style="margin-top:16px">History</h3><ul class="timeline">${history.map(h=>`<li>${esc(h.event)}<small>${esc(h.actor)} · ${esc(h.created_at)}</small></li>`).join("")}</ul>
    <div class="actions"><a class="btn accent small" id="open-full-case" href="#/admin/case/${c.id}">${esc(t("viewReportBtn"))}</a><button class="btn small" id="sv">Save status</button><button class="btn ok small" id="cp">📄 Poster + QR</button><button class="btn ghost small" id="cl">Close</button></div></div>`;
  document.body.appendChild(m);
  const fullCaseLink = m.querySelector("#open-full-case");
  if (fullCaseLink) fullCaseLink.onclick = () => m.remove();
  const revBtn = m.querySelector("#reveal-ai-btn");
  if (revBtn) revBtn.onclick = () => {
    const pan = m.querySelector("#case-ai-panel");
    if (pan) pan.style.display = "block";
    revBtn.style.display = "none";
  };
  m.onclick = e => { if (e.target===m) m.remove(); };
  m.querySelector("#cl").onclick = () => m.remove();
  m.querySelector("#cp").onclick = () => {
    openPosterModal({ ...c, photoSrc: img(c.photo) }, c.preferred_language || lang);
  };
  m.querySelector("#sv").onclick = async () => {
    await api(`/admin/cases/${id}/status`, {method:"PATCH", headers:{"Content-Type":"application/json"}, body:JSON.stringify({status:m.querySelector("#ns").value})});
    m.remove(); toast("Status updated"); casesPane(document.getElementById("pane"));
  };
}

async function sightingsPane(p){
  const rows = await api("/admin/sightings");
  p.innerHTML = `<div class="toolbar" style="justify-content:flex-end">
    <button type="button" class="btn small" id="export-sightings-btn">${esc(t("exportBtnAll"))}</button></div>
    <div class="tablewrap" id="sg-tb"></div>`;
  const tb = document.getElementById("sg-tb");
  tb.innerHTML = rows.length ? `<table><tr><th style="width:34px"><input type="checkbox" class="chk" id="chk-all" title="Select all"></th><th></th><th>Sighting ID</th><th>Location</th><th>Details</th><th>Reporter</th><th>Time</th></tr>
    ${rows.map(s=>`<tr><td><input type="checkbox" class="chk row-chk" data-id="${s.id}"></td><td><img src="${img(s.photo)}" alt="" data-zoom="${img(s.photo)}" data-cap="${esc(s.code || "#"+s.id)} · ${esc(s.location)}">${s.reconstructed_photo ? ` <img src="${img(s.reconstructed_photo)}" alt="Reconstructed" title="Investigator AI Sketch Reconstruction" style="border:2px solid var(--accent)" data-zoom="${img(s.reconstructed_photo)}" data-cap="${esc(s.code || "#"+s.id)} · ${esc(t("aiSightSketchTitle"))}">` : ""}</td><td><strong>${esc(s.code || "#"+s.id)}</strong>${s.is_sketch ? ` <span class="pill Verified">Sketch</span>` : ""}</td><td>${esc(s.location)}</td><td>${esc(s.description||"-")}</td>
    <td>${esc(s.reporter_name||"-")}<br><small>${esc(s.reporter_contact||"")}</small></td><td>${esc(s.created_at)}</td></tr>`).join("")}</table>`
    : `<div class="empty">No sightings yet.</div>`;
  wireTableSelection(tb, "export-sightings-btn", "sightings", rows);
}

async function alertsPane(p){
  const [pendingMatches, notifications] = await Promise.all([
    api("/admin/matches?status=pending"),
    api("/admin/notifications")
  ]);
  const matchHtml = pendingMatches.length
    ? `<div class="tablewrap" style="margin-bottom:24px"><table><tr><th>Detected</th><th>Case</th><th>Sighting</th><th>Confidence</th><th>Action</th></tr>
        ${pendingMatches.map(m=>`<tr><td>${esc(m.created_at)}</td><td><strong>${esc(m.case_code || "#"+m.case_id)} ${esc(m.name)}</strong><br><small>${esc(m.last_seen_location||"-")}</small></td>
        <td><strong>${esc(m.sighting_code || "#"+m.sighting_id)}</strong> ${esc(m.sighting_location)}</td><td><span class="pill pending">${m.score}% match</span></td>
        <td><a class="btn small" href="#/admin/report/${m.id}">${esc(t("viewReportBtn"))}</a></td></tr>`).join("")}</table></div>`
    : `<div class="empty" style="padding:18px 0">${esc(t("noPendingAlerts"))}</div>`;
  const notifHtml = notifications.length
    ? `<div class="tablewrap"><table><tr><th>Time</th><th>Channel</th><th>To</th><th>Status</th><th>Match</th><th>Message</th><th>Report</th></tr>
        ${notifications.map(n=>`<tr><td>${esc(n.created_at)}</td><td>${esc(n.channel)}</td><td>${esc(n.recipient)}</td>
        <td><span class="pill ${n.status==="sent"?"Verified":n.status==="failed"?"rejected":"pending"}">${esc(n.status || "logged")}</span>${n.error ? `<br><small>${esc(n.error)}</small>` : ""}</td>
        <td>${n.match_id ? `<strong>${esc(n.case_code || "#"+(n.case_id??"?"))}</strong> ${esc(n.case_name||"")} ↔ <strong>${esc(n.sighting_code || "#"+(n.sighting_id??"?"))}</strong><br><small>${n.score ?? "-"}% · <span class="pill ${esc(n.match_status||"")}">${esc(n.match_status||"-")}</span></small>` : "-"}</td>
        <td>${esc(n.message)}</td>
        <td>${n.match_id ? `<a class="btn small" href="#/admin/report/${n.match_id}">${esc(t("viewReportBtn"))}</a>` : "-"}</td></tr>`).join("")}</table></div>`
    : `<div class="empty" style="padding:18px 0">${esc(t("noAlertsYet"))}</div>`;
  p.innerHTML = `<h3 style="margin-bottom:10px">${esc(t("adminMatchAlerts"))}</h3>${matchHtml}<h3 style="margin-bottom:10px">${esc(t("familyNotifsSent"))}</h3>${notifHtml}`;
}

async function caseReportPage(caseId){
  const me = await api("/me");
  if (!me.user) return loginView();
  $app.innerHTML = `<div class="wrap"><div class="empty">${esc(t("loadingReport"))}</div></div>`;
  try{
    const data = await api("/admin/cases/" + caseId);
    const c = data.case, history = data.history || [], matches = data.matches || [];
    const prefLang = (c && c.preferred_language === "hi") ? "hi" : "en";
    const yrsMissing = c.years_missing != null ? Number(c.years_missing) : 0;
    const isOlder5 = yrsMissing > 5;
    $app.innerHTML = `<div class="wrap">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:18px">
        <div><a class="btn ghost small" href="#/admin" id="back-cases">← Back to Cases</a></div>
        <div>${esc(t("signedInAs"))} <strong>${esc(me.user)}</strong></div>
      </div>

      <div class="card" style="margin-bottom:20px">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:14px">
          <div>
            <h1>Full Investigation Report — ${esc(c.code || "#"+c.id)} (${esc(c.name)})</h1>
            <div class="facts">
              Status: <span class="pill ${esc(c.status)}">${esc(c.status)}</span> ·
              Age when missing: <strong>${c.age ?? "-"} yrs</strong>${c.current_age != null ? ` → Est. Current Age: <strong>~${c.current_age} yrs</strong>` : ""} ·
              Missing duration: <strong>${yrsMissing} yrs</strong>
            </div>
          </div>
          <div class="actions" style="margin-top:0">
            <button type="button" class="btn accent small" id="verify-aged-btn">🔍 Verify Using Face Matching Model</button>
            <button type="button" class="btn ok small" id="case-poster-btn">📄 Poster + QR</button>
          </div>
        </div>
      </div>

      <div class="row" style="margin-bottom:20px">
        <div class="card">
          <h3>Reported Photo${c.is_sketch ? " (Witness Sketch)" : ""}</h3>
          <div class="img-wrap" style="margin:10px 0 14px" data-zoom="${img(c.photo)}" data-cap="${esc(c.code || "#"+c.id)} · ${esc(c.name)}">
            <img class="thumb" style="max-height:340px" src="${img(c.photo)}" alt="Reported">
            <span class="enlarge-hint">${esc(t("clickEnlarge"))}</span>
          </div>
          <div class="facts">
            <strong>Full Name:</strong> ${esc(c.name)}<br>
            <strong>Gender:</strong> ${esc(c.gender || "-")}<br>
            <strong>Date Missing:</strong> ${esc(c.date_missing || "-")}<br>
            <strong>Last Seen:</strong> ${esc(c.last_seen_location || "-")}<br>
            <strong>Identifying Marks:</strong> ${esc(c.marks || "-")}<br>
            <strong>Sketch Input:</strong> ${c.is_sketch ? "<strong>Yes</strong>" : "No"} · <strong>Alert Lang:</strong> ${prefLang === "hi" ? "हिंदी (Hindi)" : "English"}<br>
            <strong>Contact:</strong> ${esc(c.contact_name || "-")} · ${esc(c.contact_phone || "-")} · ${esc(c.contact_email || "-")}
          </div>
        </div>

        <div class="card">
          <h3>${esc(t("aiAgedTitle"))} (Investigator Only)</h3>
          ${c.aged_photo ? `
            <div class="notice" style="margin:8px 0 12px;border-left-color:var(--accent)">
              Missing <strong>${yrsMissing} years (&gt; 5 years)</strong>: Estimated appearance at age <strong>~${c.aged_target_age ?? c.current_age ?? "?"} yrs</strong>.
            </div>
            <div class="img-wrap" style="margin-bottom:10px" data-zoom="${img(c.aged_photo)}" data-cap="${esc(c.code || "#"+c.id)} · ${esc(t("aiAgedTitle"))}">
              <img class="thumb" style="max-height:340px" src="${img(c.aged_photo)}" alt="Age progressed">
              <span class="enlarge-hint">${esc(t("clickEnlarge"))}</span>
            </div>
            ${c.age_engine ? `<small style="color:var(--muted)">Age Model: ${esc(c.age_engine)}</small>` : ""}
            <div style="margin-top:8px"><button type="button" class="btn ghost small" id="regen-aged-btn">↻ Regenerate Aged Image</button></div>
          ` : `<div class="empty" style="padding:28px 12px">${isOlder5 ? `${data.age_error ? `Could not form aged image: ${esc(data.age_error)}` : "Age-progressed visual could not be generated yet for this photo."}<br><br><button type="button" class="btn accent small" id="gen-aged-btn">↻ Generate Aged Image Now</button>` : `Missing ${yrsMissing} yrs (≤ 5 years). Age progression image is generated only when missing for more than 5 years.`}</div>`}

          ${c.reconstructed_photo ? `
            <h3 style="margin-top:18px">${esc(t("aiCaseSketchTitle"))}</h3>
            <div class="img-wrap" style="margin-top:8px" data-zoom="${img(c.reconstructed_photo)}" data-cap="${esc(c.code || "#"+c.id)} · ${esc(t("aiCaseSketchTitle"))}">
              <img class="thumb" style="max-height:260px" src="${img(c.reconstructed_photo)}" alt="Sketch Reconstructed">
              <span class="enlarge-hint">${esc(t("clickEnlarge"))}</span>
            </div>
          ` : ""}
        </div>
      </div>

      <div class="card" style="margin-bottom:20px">
        <h3>Biometric Verification Against Sightings (${matches.length} Match${matches.length === 1 ? "" : "es"} Found)</h3>
        ${matches.length ? `<div class="tablewrap" style="margin-top:10px"><table><tr><th>Sighting</th><th>Location</th><th>Overall Score</th><th>Aged Face Verification</th><th>Channel</th><th>Status</th><th>Action</th></tr>
          ${matches.map(m => `<tr>
            <td><img src="${img(m.sighting_photo)}" alt="" style="width:44px;height:44px;object-fit:cover;border-radius:6px;vertical-align:middle;margin-right:8px" data-zoom="${img(m.sighting_photo)}" data-cap="${esc(m.sighting_code)}"><strong>${esc(m.sighting_code)}</strong></td>
            <td>${esc(m.sighting_location)}<br><small>${esc(m.seen_at || "")}</small></td>
            <td><strong>${m.score}%</strong></td>
            <td>${m.aged_score != null ? `<span class="pill ${m.aged_score >= 60 ? "Verified" : "pending"}">${m.aged_score}% (dist ${Number(m.aged_distance).toFixed(4)})</span>` : "-"}</td>
            <td>${matchViaBadge(m.matched_via)}</td>
            <td><span class="pill ${esc(m.status)}">${esc(m.status)}</span></td>
            <td><a class="btn small" href="#/admin/report/${m.id}">${esc(t("viewReportBtn"))}</a></td>
          </tr>`).join("")}</table></div>`
        : `<div class="empty" style="padding:18px 0">No sighting matches detected yet. Click <strong>Verify Using Face Matching Model</strong> above anytime new sightings arrive.</div>`}
      </div>

      <div class="card">
        <h3>${esc(t("timelineHeading"))}</h3>
        ${history.length ? `<ul class="timeline">${history.map(h => `<li>${esc(h.event)}<small>${esc(h.actor)} · ${esc(h.created_at)}</small></li>`).join("")}</ul>` : `<div class="empty">No history events.</div>`}
      </div>
    </div>`;

    document.getElementById("back-cases").onclick = () => { tab = "cases"; };
    document.getElementById("case-poster-btn").onclick = () => openPosterModal({ ...c, photoSrc: img(c.photo), is_sketch: Boolean(c.is_sketch) }, c.preferred_language || lang);
    const vBtn = document.getElementById("verify-aged-btn");
    const runVerify = async (btnEl, defaultTxt, regen = false) => {
      btnEl.disabled = true; btnEl.textContent = "Processing…";
      try {
        const res = await postJSON(`/admin/cases/${caseId}/verify-aged`, { regen });
        if (res.age_error) toast(`Aging note: ${res.age_error}`);
        else toast(regen ? `Aged image regenerated & checked (${res.matches.length} match(es))` : `Verification complete: ${res.matches.length} match(es) (${res.new_matches} new)`);
        caseReportPage(caseId);
      } catch (ex) {
        toast(ex.message); btnEl.disabled = false; btnEl.textContent = defaultTxt;
      }
    };
    if (vBtn) vBtn.onclick = () => runVerify(vBtn, "🔍 Verify Using Face Matching Model", false);
    const genBtn = document.getElementById("gen-aged-btn");
    if (genBtn) genBtn.onclick = () => runVerify(genBtn, "↻ Generate Aged Image Now", true);
    const regenBtn = document.getElementById("regen-aged-btn");
    if (regenBtn) regenBtn.onclick = () => runVerify(regenBtn, "↻ Regenerate Aged Image", true);
  } catch (ex) {
    if (ex.status === 401) return loginView();
    $app.innerHTML = `<div class="wrap"><div class="card"><div class="error">${esc(ex.message)}</div><a class="btn ghost small" href="#/admin">${esc(t("backToDash"))}</a></div></div>`;
  }
}

async function reportDetailPage(matchId){
  const me = await api("/me");
  if (!me.user) return loginView();
  $app.innerHTML = `<div class="wrap"><div class="empty">${esc(t("loadingReport"))}</div></div>`;
  try{
    const {match:m, case:c, sighting:s, history, notifications, gps_distance_km} = await api("/admin/matches/" + matchId);
    const lvl = m.score >= 75 ? "hi" : m.score >= 50 ? "mid" : "lo";
    const prefLang = (c && c.preferred_language === "hi") ? "hi" : "en";
    const mapLink = (lat, lng) => (lat != null && lng != null)
      ? ` <a href="https://www.openstreetmap.org/?mlat=${lat}&mlon=${lng}#map=16/${lat}/${lng}" target="_blank" rel="noopener noreferrer">${esc(t("viewMapLink"))}</a>`
      : "";
    $app.innerHTML = `<div class="wrap">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:18px">
        <div>
          <a class="btn ghost small" href="#/admin" id="back-alerts">${esc(t("backToAlerts"))}</a>
        </div>
        <div>${esc(t("signedInAs"))} <strong>${esc(me.user)}</strong></div>
      </div>

      <div class="card" style="margin-bottom:20px">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px">
          <div>
            <h1>Match Report #${m.id}</h1>
            <div class="facts">Detected: ${esc(m.created_at)} · Cosine distance: ${Number(m.distance).toFixed(4)} · ${matchViaBadge(m.matched_via)} · Alert Language: <strong>${prefLang === "hi" ? "हिंदी (Hindi)" : "English"}</strong>
              ${gps_distance_km != null ? ` · 📍 GPS Distance: <strong>${gps_distance_km} km</strong>` : ""}
              ${m.reviewed_by ? `<br>Last reviewed by <strong>${esc(m.reviewed_by)}</strong> on ${esc(m.reviewed_at)}` : ""}
            </div>
          </div>
          <div class="score ${lvl}"><b>${m.score}%</b>match<br><span class="pill ${esc(m.status)}">${esc(m.status)}</span></div>
        </div>
        <div class="actions" style="justify-content:flex-start;margin-top:16px">
          ${m.status !== "verified" ? `<button class="btn ok small" data-act="verify">${esc(t("verifyNotifyBtn"))}</button>` : `<button class="btn small" data-act="notify">${esc(t("sendCustomAlertBtn"))}</button>`}
          <a class="btn accent small" href="/api/admin/matches/${m.id}/pdf" download="MPIS_Match_Report_${m.id}.pdf">${esc(t("exportPdfBtn"))}</a>
          ${m.status !== "rejected" ? `<button class="btn bad small" data-act="reject">${esc(t("markNotSameBtn"))}</button>` : ""}
          ${m.status !== "pending" ? `<button class="btn ghost small" data-act="reopen">${esc(t("reopenBtn"))}</button>` : ""}
        </div>
      </div>

      <div class="row" style="margin-bottom:20px">
        <div class="card">
          <h2>${esc(t("missingReportHeading"))}</h2>
          ${c ? `
            <div class="img-wrap" style="margin-bottom:14px" data-zoom="${img(c.photo)}" data-cap="${esc(c.code || "#"+c.id)} · ${esc(c.name)}">
              <img class="thumb" style="max-height:340px" src="${img(c.photo)}" alt="Missing person">
              <span class="enlarge-hint">${esc(t("clickEnlarge"))}</span>
            </div>
            <div class="facts">
              <strong>${esc(c.code || "#"+c.id)}: ${esc(c.name)}</strong> <span class="pill ${esc(c.status)}">${esc(c.status)}</span><br><br>
              <strong>Age when missing / Now:</strong> ${c.age ?? "-"} yrs${c.current_age != null ? ` → ~${c.current_age} yrs` : ""} · ${esc(c.gender || "-")}<br>
              <strong>Date missing:</strong> ${esc(c.date_missing || "-")}${c.years_missing != null ? ` (${c.years_missing} yrs missing)` : ""}<br>
              <strong>Last seen location:</strong> ${esc(c.last_seen_location || "-")}${mapLink(c.latitude, c.longitude)}<br>
              <strong>Identifying marks:</strong> ${esc(c.marks || "-")}<br>
              <strong>Sketch detected:</strong> ${c.is_sketch ? "Yes" : "No"} · <strong>Alert Language:</strong> ${prefLang === "hi" ? "हिंदी (Hindi)" : "English"}<br>
              <strong>Contact person:</strong> ${esc(c.contact_name || "-")}<br>
              <strong>Phone:</strong> ${esc(c.contact_phone || "-")}<br>
              <strong>Email:</strong> ${esc(c.contact_email || "-")}<br>
              <strong>Registered:</strong> ${esc(c.created_at)}<br>
              <strong>Updated:</strong> ${esc(c.updated_at)}
            </div>
          ` : `<div class="empty">Case record not found.</div>`}
        </div>

        <div class="card">
          <h2>${esc(t("sightingReportHeading"))}</h2>
          ${s ? `
            <div class="img-wrap" style="margin-bottom:14px" data-zoom="${img(s.photo)}" data-cap="${esc(s.code || "#"+s.id)} · ${esc(s.location)}">
              <img class="thumb" style="max-height:340px" src="${img(s.photo)}" alt="Sighting">
              <span class="enlarge-hint">${esc(t("clickEnlarge"))}</span>
            </div>
            <div class="facts">
              <strong>${esc(s.code || "#"+s.id)}</strong><br><br>
              <strong>Location seen:</strong> ${esc(s.location)}${mapLink(s.latitude, s.longitude)}<br>
              <strong>Description:</strong> ${esc(s.description || "-")}<br>
              <strong>Sketch detected:</strong> ${s.is_sketch ? "Yes" : "No"}<br>
              <strong>Reporter name:</strong> ${esc(s.reporter_name || "-")}<br>
              <strong>Reporter contact:</strong> ${esc(s.reporter_contact || "-")}<br>
              <strong>Reported at:</strong> ${esc(s.created_at)}
            </div>
          ` : `<div class="empty">Sighting record not found.</div>`}
        </div>
      </div>

      ${(c && (c.aged_photo || c.reconstructed_photo)) || (s && s.reconstructed_photo) ? `<div class="card" style="margin-bottom:20px">
        <h3>${esc(t("aiVisualsHeading"))}</h3>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin-top:12px">
          ${c && c.aged_photo ? `<div>
            <div style="font-weight:600;margin-bottom:6px">${esc(t("aiAgedTitle"))} (${c.years_missing ?? ">5"} yrs missing, ~${c.aged_target_age ?? c.current_age ?? "?"} yrs)</div>
            <div class="img-wrap" data-zoom="${img(c.aged_photo)}" data-cap="${esc(c.code || "#"+c.id)} · ${esc(t("aiAgedTitle"))}">
              <img class="thumb" style="max-height:260px" src="${img(c.aged_photo)}" alt="Age progressed">
              <span class="enlarge-hint">${esc(t("clickEnlarge"))}</span>
            </div>
            ${c.age_engine ? `<small style="display:block;color:var(--muted);margin-top:4px">Age Model: ${esc(c.age_engine)}</small>` : ""}
            ${m.aged_score != null ? `<div style="margin-top:4px"><span class="pill ${m.aged_score >= 60 ? "Verified" : "pending"}">Face Model Verified on Aged Image: ${m.aged_score}% (dist ${Number(m.aged_distance).toFixed(4)})</span></div>` : ""}
          </div>` : ""}
          ${c && c.reconstructed_photo ? `<div>
            <div style="font-weight:600;margin-bottom:6px">${esc(t("aiCaseSketchTitle"))}</div>
            <div class="img-wrap" data-zoom="${img(c.reconstructed_photo)}" data-cap="${esc(c.code || "#"+c.id)} · ${esc(t("aiCaseSketchTitle"))}">
              <img class="thumb" style="max-height:260px" src="${img(c.reconstructed_photo)}" alt="Case Sketch AI">
              <span class="enlarge-hint">${esc(t("clickEnlarge"))}</span>
            </div>
            ${c.sketch_engine ? `<small style="color:var(--muted)">Engine: ${esc(c.sketch_engine)}</small>` : ""}
          </div>` : ""}
          ${s && s.reconstructed_photo ? `<div>
            <div style="font-weight:600;margin-bottom:6px">${esc(t("aiSightSketchTitle"))}</div>
            <div class="img-wrap" data-zoom="${img(s.reconstructed_photo)}" data-cap="${esc(s.code || "#"+s.id)} · ${esc(t("aiSightSketchTitle"))}">
              <img class="thumb" style="max-height:260px" src="${img(s.reconstructed_photo)}" alt="Sighting Sketch AI">
              <span class="enlarge-hint">${esc(t("clickEnlarge"))}</span>
            </div>
            ${s.sketch_engine ? `<small style="color:var(--muted)">Engine: ${esc(s.sketch_engine)}</small>` : ""}
          </div>` : ""}
        </div>
      </div>` : ""}

      <div class="row">
        <div class="card">
          <h3>${esc(t("timelineHeading"))}</h3>
          ${history.length ? `<ul class="timeline">${history.map(h=>`<li>${esc(h.event)}<small>${esc(h.actor)} · ${esc(h.created_at)}</small></li>`).join("")}</ul>`
            : `<div class="empty">No history events.</div>`}
        </div>
        <div class="card">
          <h3>${esc(t("alertsForMatchHeading"))}</h3>
          ${notifications.length ? `<div class="tablewrap"><table><tr><th>Time</th><th>Channel</th><th>To</th><th>Status</th><th>Message</th></tr>
            ${notifications.map(n=>`<tr><td>${esc(n.created_at)}</td><td>${esc(n.channel)}</td><td>${esc(n.recipient)}</td><td><span class="pill ${n.status==="sent"?"Verified":n.status==="failed"?"rejected":"pending"}">${esc(n.status || "logged")}</span></td><td>${esc(n.message)}</td></tr>`).join("")}
            </table></div>` : `<div class="empty">${esc(t("noAlertsYet"))}</div>`}
        </div>
      </div>
    </div>`;

    document.getElementById("back-alerts").onclick = () => { tab = "alerts"; };
    $app.querySelectorAll("[data-act]").forEach(btn => btn.onclick = async () => {
      const act = btn.dataset.act;
      if (act === "verify" || act === "notify") {
        const templates = buildAlertTemplates({
          contactName: c && c.contact_name,
          personName: c && c.name,
          caseCode: (c && (c.code || "#" + c.id)) || "Case",
          loc: (s && s.location) || (c && c.last_seen_location),
        });
        openAlertModal({
          title: act === "verify" ? t("modalVerifyTitle") : t("modalResendTitle"),
          submitLabel: act === "verify" ? t("modalVerifyBtn") : t("modalSendNowBtn"),
          contactName: (c && c.contact_name) || "Family",
          phone: c && c.contact_phone,
          email: c && c.contact_email,
          preferredLang: prefLang,
          templates,
          onSend: async (msg) => {
            const res = await postJSON(`/admin/matches/${matchId}/${act}`, { message: msg });
            const summary = (res.results || []).map(r => `${r.channel}: ${r.status}`).join(" · ");
            toast(summary ? `Updated (${summary})` : "Report updated");
            reportDetailPage(matchId);
          },
        });
        return;
      }
      if (act === "reject" && !confirm(t("confirmReject"))) return;
      btn.disabled = true;
      try{
        await postJSON(`/admin/matches/${matchId}/${act}`, {});
        toast("Report updated");
        reportDetailPage(matchId);
      }catch(ex){ toast(ex.message); btn.disabled = false; }
    });
  }catch(ex){
    if (ex.status === 401) return loginView();
    $app.innerHTML = `<div class="wrap"><div class="card"><div class="error">${esc(ex.message)}</div><a class="btn ghost small" href="#/admin">${esc(t("backToDash"))}</a></div></div>`;
  }
}

router();
