import base64
import os
import sqlite3
from datetime import datetime, timedelta
from collections import deque

import numpy as np
import pandas as pd
import streamlit as st
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error

# -------------------- DATABASE --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "deepcrypt.db")

FEATURES = ["failed_logins", "new_device", "unusual_hour", "rapid_messages", "tamper_flag"]

st.set_page_config(page_title="DeepCrypt AI", page_icon="🔐", layout="wide")


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sender TEXT NOT NULL,
            receiver TEXT NOT NULL,
            ciphertext TEXT NOT NULL,
            salt TEXT NOT NULL,
            nonce TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT NOT NULL,
            category TEXT NOT NULL,
            details TEXT NOT NULL,
            risk REAL NOT NULL,
            created_at TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY
        )""")
        # Automatically recorded activity used by the risk analyser.
        con.execute("""CREATE TABLE IF NOT EXISTS security_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            event_type TEXT NOT NULL,
            details TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        con.executemany(
            "INSERT OR IGNORE INTO users(username) VALUES (?)",
            [("Madeeha",), ("User B",), ("Tabeer",), ("Sadaf",)]
        )


def record_event(username, event_type, details=""):
    with db() as con:
        con.execute(
            "INSERT INTO security_events(username,event_type,details,created_at) VALUES (?,?,?,?)",
            (username, event_type, details, datetime.now().isoformat(timespec="seconds"))
        )


# -------------------- ENCRYPTION --------------------
def derive_key(passphrase: str, salt: bytes) -> bytes:
    if len(passphrase) < 8:
        raise ValueError("Shared passphrase kam az kam 8 characters ka hona chahiye.")
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=310000
    )
    return kdf.derive(passphrase.encode("utf-8"))


def encrypt_message(message: str, passphrase: str):
    salt = os.urandom(16)
    nonce = os.urandom(12)
    key = derive_key(passphrase, salt)
    ciphertext = AESGCM(key).encrypt(nonce, message.encode("utf-8"), None)
    return (
        base64.b64encode(ciphertext).decode(),
        base64.b64encode(salt).decode(),
        base64.b64encode(nonce).decode()
    )


def decrypt_message(ciphertext_b64: str, salt_b64: str, nonce_b64: str, passphrase: str):
    ciphertext = base64.b64decode(ciphertext_b64)
    salt = base64.b64decode(salt_b64)
    nonce = base64.b64decode(nonce_b64)
    key = derive_key(passphrase, salt)
    return AESGCM(key).decrypt(nonce, ciphertext, None).decode("utf-8")


# -------------------- AI MODELS --------------------
def load_demo_data():
    # Synthetic teaching data. This is not real-world threat telemetry.
    rng = np.random.default_rng(17)
    n = 1200
    failed = rng.integers(0, 9, n)
    new_device = rng.integers(0, 2, n)
    unusual = rng.integers(0, 2, n)
    rapid = rng.integers(0, 16, n)
    tamper = rng.integers(0, 2, n)
    risk = np.clip(
        failed * 5 + new_device * 18 + unusual * 12 +
        rapid * 2.5 + tamper * 42 + rng.normal(0, 8, n),
        0, 100
    )
    labels = (risk >= 42).astype(int)
    X = pd.DataFrame({
        "failed_logins": failed,
        "new_device": new_device,
        "unusual_hour": unusual,
        "rapid_messages": rapid,
        "tamper_flag": tamper
    })
    return X, labels, risk


@st.cache_resource
def train_models():
    X, y, risk = load_demo_data()
    X_train, X_test, y_train, y_test, r_train, r_test = train_test_split(
        X, y, risk, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    tree = DecisionTreeClassifier(max_depth=5, random_state=42)
    tree.fit(X_train, y_train)

    knn = KNeighborsClassifier(n_neighbors=7)
    knn.fit(X_train_scaled, y_train)

    reg = LinearRegression()
    reg.fit(X_train, r_train)

    metrics = {
        "Decision Tree accuracy": accuracy_score(y_test, tree.predict(X_test)),
        "KNN accuracy": accuracy_score(y_test, knn.predict(X_test_scaled)),
        "Linear Regression MAE": mean_absolute_error(r_test, reg.predict(X_test))
    }
    return scaler, tree, knn, reg, metrics


def get_messages():
    with db() as con:
        return con.execute("SELECT * FROM messages ORDER BY id DESC").fetchall()


def get_auto_features(username):
    """Build features from events the app actually records."""
    now = datetime.now()
    recent_5 = (now - timedelta(minutes=5)).isoformat(timespec="seconds")
    recent_24 = (now - timedelta(hours=24)).isoformat(timespec="seconds")

    with db() as con:
        rapid_messages = con.execute(
            """SELECT COUNT(*) FROM security_events
               WHERE username=? AND event_type='message_sent' AND created_at>=?""",
            (username, recent_5)
        ).fetchone()[0]

        failed_checks = con.execute(
            """SELECT COUNT(*) FROM security_events
               WHERE username=? AND event_type IN ('decrypt_failed','tamper_detected')
               AND created_at>=?""",
            (username, recent_24)
        ).fetchone()[0]

    # This prototype has no real login/device-authentication system.
    # Therefore failed_logins and new_device cannot honestly be measured.
    failed_logins = 0
    new_device = 0
    unusual_hour = int(now.hour < 6 or now.hour >= 23)
    tamper_flag = int(failed_checks > 0)

    return pd.DataFrame([{
        "failed_logins": failed_logins,
        "new_device": new_device,
        "unusual_hour": unusual_hour,
        "rapid_messages": min(int(rapid_messages), 20),
        "tamper_flag": tamper_flag
    }]), int(rapid_messages), int(failed_checks)


def run_automatic_risk(username, save=True):
    sample, rapid_count, failed_checks = get_auto_features(username)
    scaler, tree, knn, reg, _ = train_models()

    tree_result = int(tree.predict(sample)[0])
    knn_result = int(knn.predict(scaler.transform(sample))[0])
    risk_score = float(np.clip(reg.predict(sample)[0], 0, 100))

    suspicious = risk_score >= 65 or tree_result == 1 or knn_result == 1
    if save and suspicious:
        with db() as con:
            # Avoid creating the same alert repeatedly on every page refresh.
            latest = con.execute(
                """SELECT created_at FROM alerts
                   WHERE user=? AND category='Automatic AI risk warning'
                   ORDER BY id DESC LIMIT 1""",
                (username,)
            ).fetchone()
            recent_duplicate = False
            if latest:
                try:
                    recent_duplicate = datetime.fromisoformat(latest["created_at"]) >= datetime.now() - timedelta(minutes=2)
                except ValueError:
                    pass
            if not recent_duplicate:
                con.execute(
                    """INSERT INTO alerts(user,category,details,risk,created_at)
                       VALUES (?,?,?,?,?)""",
                    (
                        username,
                        "Automatic AI risk warning",
                        f"Rapid messages in last 5 min={rapid_count}; failed decrypt/tamper checks in last 24h={failed_checks}.",
                        risk_score,
                        datetime.now().isoformat(timespec="seconds")
                    )
                )

    return {
        "risk": risk_score,
        "tree": tree_result,
        "knn": knn_result,
        "suspicious": suspicious,
        "rapid": rapid_count,
        "failed_checks": failed_checks,
        "features": sample.iloc[0].to_dict()
    }


# -------------------- SEARCH ALGORITHMS --------------------
def event_graph():
    return {
        "Login": ["Device Check", "Session Start"],
        "Device Check": ["Known Device", "New Device"],
        "New Device": ["Risk Analysis"],
        "Known Device": ["Risk Analysis"],
        "Session Start": ["Message Sent"],
        "Message Sent": ["Integrity Check"],
        "Integrity Check": ["Verified", "Tampering Alert"],
        "Risk Analysis": ["Allow Session", "Extra Verification"],
    }


def bfs(graph, start):
    seen, order, q = set(), [], deque([start])
    while q:
        node = q.popleft()
        if node not in seen:
            seen.add(node)
            order.append(node)
            q.extend(graph.get(node, []))
    return order


def dfs(graph, start):
    seen, order, stack = set(), [], [start]
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            order.append(node)
            stack.extend(reversed(graph.get(node, [])))
    return order


def binary_search(sorted_ids, target):
    lo, hi = 0, len(sorted_ids) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if sorted_ids[mid] == target:
            return mid
        if sorted_ids[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


# -------------------- APP START --------------------
init_db()
scaler, tree, knn, reg, metrics = train_models()

st.title("🔐 DeepCrypt AI")
st.caption("AI-Powered Adaptive Encryption & Intelligent Threat Prediction — University Prototype")
st.info(
    "Educational prototype: uses AES-GCM encryption and demonstration AI data. "
    "It is not a production-ready messaging service."
)

pages = ["Overview", "Secure Chat", "AI Risk Analyzer", "AI & Search Lab", "Security History"]
page = st.sidebar.radio("Navigation", pages)

with db() as con:
    users = [r["username"] for r in con.execute(
        "SELECT username FROM users ORDER BY username"
    ).fetchall()]

st.sidebar.subheader("Demo identity")
current_user = st.sidebar.selectbox("You are", users)

with st.sidebar.expander("Add demo user"):
    new_user = st.text_input("Username", key="new_user")
    if st.button("Add user"):
        name = new_user.strip()
        if name:
            try:
                with db() as con:
                    con.execute("INSERT INTO users(username) VALUES (?)", (name,))
                st.success("User added. Select it after the page refreshes.")
                st.rerun()
            except sqlite3.IntegrityError:
                st.warning("Ye username pehle se mojood hai.")
        else:
            st.warning("Username enter karein.")


if page == "Overview":
    st.subheader("Project overview")
    c1, c2, c3 = st.columns(3)
    with db() as con:
        msg_count = con.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        alert_count = con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
    c1.metric("Encrypted messages", msg_count)
    c2.metric("Security alerts", alert_count)
    c3.metric("AI models", "3")

    st.markdown("""
    **DeepCrypt AI** combines two subject areas:

    - **Information Security:** AES-GCM encryption, password-based key derivation,
      authenticated decryption, and message-tampering detection.
    - **Artificial Intelligence:** Linear Regression risk estimation, Decision Tree
      classification, and KNN classification.
    - **Search / Algorithms:** BFS and DFS for exploring a sample security-event graph;
      Binary Search for locating a message ID in sorted records.
    """)
    st.warning(
        "AI models are trained on generated demonstration data. Their scores are educational "
        "outputs, not real-world threat-detection accuracy."
    )
    st.subheader("How the system works")
    st.write(
        "Sender writes a message → AES-GCM encrypts it → receiver enters the shared "
        "passphrase → authenticated decryption verifies message integrity. Recorded "
        "message activity is automatically passed to the AI risk analyser."
    )


elif page == "Secure Chat":
    st.subheader("Secure messaging")
    st.caption(
        "Classroom demo: both users must use the same demo passphrase, exchanged separately. "
        "Do not use a real password."
    )
    recipients = [u for u in users if u != current_user]

    if not recipients:
        st.warning("Pehle ek aur demo user add karein.")
    else:
        recipient = st.selectbox("Send to", recipients)
        passphrase = st.text_input(
            "Shared demo passphrase",
            type="password",
            help="At least 8 characters. Receiver needs the same passphrase."
        )
        message = st.text_area("Your message", placeholder="Type a private message...")

        if st.button("Encrypt and send", type="primary"):
            if not message.strip():
                st.error("Message empty hai.")
            else:
                try:
                    ctext, salt, nonce = encrypt_message(message, passphrase)
                    created = datetime.now().isoformat(timespec="seconds")
                    with db() as con:
                        con.execute(
                            """INSERT INTO messages
                               (sender,receiver,ciphertext,salt,nonce,created_at)
                               VALUES (?,?,?,?,?,?)""",
                            (current_user, recipient, ctext, salt, nonce, created)
                        )
                    record_event(current_user, "message_sent", f"Message sent to {recipient}")
                    result = run_automatic_risk(current_user)
                    st.success("Message encrypted and sent. Sender copy inbox mein show nahi hogi.")
                    if result["suspicious"]:
                        st.warning(
                            f"Automatic AI check: elevated demo risk ({result['risk']:.1f}/100). "
                            "Security History mein alert check karein."
                        )
                    else:
                        st.info(
                            f"Automatic AI check complete: estimated demo risk "
                            f"{result['risk']:.1f}/100."
                        )
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    st.divider()
    st.subheader("Inbox")
    st.caption("Yahan sirf current receiver ke incoming messages show honge. Sent messages yahan hide hain.")

    chat_pass = st.text_input(
        "Passphrase to decrypt incoming messages",
        type="password",
        key="chat_pass"
    )

    # IMPORTANT: only messages addressed TO this user are shown.
    incoming_rows = [
        row for row in get_messages()
        if row["receiver"] == current_user
    ]

    if not incoming_rows:
        st.info("Abhi aap ke inbox mein koi incoming message nahi.")
    else:
        for row in incoming_rows:
            label = f'#{row["id"]} · {row["sender"]} → {row["receiver"]} · {row["created_at"]}'
            with st.expander(label):
                st.caption("Incoming encrypted message")
                st.code(
                    row["ciphertext"][:180] + ("..." if len(row["ciphertext"]) > 180 else ""),
                    language="text"
                )
                if st.button("Decrypt / verify", key=f"dec_{row['id']}"):
                    try:
                        plain = decrypt_message(
                            row["ciphertext"], row["salt"], row["nonce"], chat_pass
                        )
                        st.session_state[f"plain_{row['id']}"] = plain
                        st.session_state[f"verified_{row['id']}"] = True
                    except Exception:
                        st.session_state[f"plain_{row['id']}"] = None
                        st.session_state[f"verified_{row['id']}"] = False
                        record_event(current_user, "decrypt_failed", f"Failed to decrypt message #{row['id']}")
                        with db() as con:
                            con.execute(
                                """INSERT INTO alerts(user,category,details,risk,created_at)
                                   VALUES (?,?,?,?,?)""",
                                (
                                    current_user,
                                    "Decryption / integrity failure",
                                    f"Message #{row['id']} could not be authenticated or decrypted.",
                                    90.0,
                                    datetime.now().isoformat(timespec="seconds")
                                )
                            )
                        run_automatic_risk(current_user)

                if st.session_state.get(f"verified_{row['id']}") is True:
                    st.success("Authentication successful — message integrity verified.")
                    st.write(st.session_state.get(f"plain_{row['id']}"))
                elif st.session_state.get(f"verified_{row['id']}") is False:
                    st.error(
                        "Verification failed. Wrong passphrase or message alteration detected. "
                        "Message display nahi kiya gaya."
                    )

                if st.button("Run safe tamper test", key=f"tamper_{row['id']}"):
                    try:
                        raw = bytearray(base64.b64decode(row["ciphertext"]))
                        if raw:
                            raw[-1] ^= 1
                        altered = base64.b64encode(bytes(raw)).decode()
                        decrypt_message(altered, row["salt"], row["nonce"], chat_pass)
                        st.error("Unexpected: altered message passed verification.")
                    except Exception:
                        st.warning("Tamper test successful: altered ciphertext failed authentication.")
                        record_event(current_user, "tamper_detected", f"Tamper test for message #{row['id']}")
                        with db() as con:
                            con.execute(
                                """INSERT INTO alerts(user,category,details,risk,created_at)
                                   VALUES (?,?,?,?,?)""",
                                (
                                    current_user,
                                    "Tamper test detected",
                                    f"Demo tampering detected for message #{row['id']}.",
                                    95.0,
                                    datetime.now().isoformat(timespec="seconds")
                                )
                            )
                        run_automatic_risk(current_user)


elif page == "AI Risk Analyzer":
    st.subheader("Automatic AI risk analysis")
    st.write(
        "Ab manual sliders ki zaroorat nahi. System app ke recorded events se "
        "available activity features khud calculate karta hai."
    )

    result = run_automatic_risk(current_user, save=False)
    a, b, c = st.columns(3)
    a.metric("AI risk estimate", f'{result["risk"]:.1f}/100')
    b.metric("Decision Tree", "Suspicious" if result["tree"] else "Likely normal")
    c.metric("KNN", "Suspicious" if result["knn"] else "Likely normal")

    if result["suspicious"]:
        st.error("Elevated demo risk detected. Security History mein alert review karein.")
    else:
        st.success("Current recorded activity ka estimated risk lower hai.")

    st.subheader("Automatically detected activity")
    st.write(f'**Messages sent in last 5 minutes:** {result["rapid"]}')
    st.write(f'**Failed decrypt / tamper checks in last 24 hours:** {result["failed_checks"]}')
    st.write(
        f'**Unusual hour indicator:** {"Yes" if result["features"]["unusual_hour"] else "No"}'
    )
    st.info(
        "Important limitation: is prototype mein real login/password authentication aur device "
        "fingerprinting nahi hai. Is liye failed login attempts aur new-device detection ko "
        "abhi actual data se measure nahi kiya ja sakta. Un values ko fake count nahi kiya ja raha."
    )

    with st.expander("Model evaluation (synthetic test set)"):
        for key, value in metrics.items():
            st.write(f"**{key}:** {value:.3f}")


elif page == "AI & Search Lab":
    st.subheader("AI algorithms and searching techniques")
    st.markdown("### BFS and DFS — security event graph")
    graph = event_graph()
    start = st.selectbox("Start node", list(graph.keys()))
    col1, col2 = st.columns(2)
    col1.write("**BFS order**")
    col1.code(" → ".join(bfs(graph, start)))
    col2.write("**DFS order**")
    col2.code(" → ".join(dfs(graph, start)))
    st.caption(
        "Illustrative event graph. Traversal shows how an investigation engine "
        "can explore connected security events."
    )

    st.divider()
    st.markdown("### Binary Search — find a message ID")
    ids = sorted([row["id"] for row in get_messages()])
    if ids:
        target = st.number_input(
            "Message ID to find", min_value=1, step=1, value=int(ids[0])
        )
        if st.button("Search message ID"):
            pos = binary_search(ids, int(target))
            if pos >= 0:
                st.success(f"Message ID {int(target)} found at sorted-list index {pos}.")
            else:
                st.warning("Message ID not found.")
    else:
        st.info("Search ke liye pehle Secure Chat mein demo message send karein.")

    st.divider()
    st.markdown("### AI model roles")
    st.dataframe(
        pd.DataFrame([
            ["Linear Regression", "Continuous risk score estimate", "Supervised regression"],
            ["Decision Tree", "Normal / suspicious classification", "Supervised classification"],
            ["KNN", "Compare session with similar examples", "Instance-based classification"],
            ["BFS", "Explore event graph level by level", "Graph search"],
            ["DFS", "Explore connected event paths", "Graph search"],
            ["Binary Search", "Find an ID in sorted records", "Searching algorithm"],
        ], columns=["Algorithm", "DeepCrypt use", "Category"]),
        use_container_width=True,
        hide_index=True
    )


elif page == "Security History":
    st.subheader("Security alert history")
    with db() as con:
        alerts = con.execute("SELECT * FROM alerts ORDER BY id DESC").fetchall()
    if alerts:
        st.dataframe(
            pd.DataFrame([dict(row) for row in alerts]),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Abhi koi alerts record nahi hue.")

    st.subheader("Stored encrypted message records")
    messages = get_messages()
    if messages:
        st.dataframe(
            pd.DataFrame([{
                "ID": row["id"],
                "Sender": row["sender"],
                "Receiver": row["receiver"],
                "Encrypted data (preview)": row["ciphertext"][:45] + "...",
                "Created": row["created_at"]
            } for row in messages]),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No messages yet.")

    st.subheader("Automatically recorded security activity")
    with db() as con:
        events = con.execute(
            "SELECT * FROM security_events ORDER BY id DESC"
        ).fetchall()
    if events:
        st.dataframe(
            pd.DataFrame([dict(row) for row in events]),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Abhi automatic activity events record nahi hue.")
