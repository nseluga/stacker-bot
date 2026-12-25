// Push for the phone apps, with no dependencies. Configured by env; with neither part set, makePusher returns null
// and the server sends no pushes.
// Apple (APNs), for the iOS app: HTTP/2 to Apple, auth by a token signed with the team's .p8 key.
//   APNS_KEY_FILE  path to AuthKey_XXXX.p8      APNS_KEY_ID  its 10-char key id      APNS_TEAM_ID  Apple team id
//   APNS_TOPIC     the app's bundle id (default org.stackerbot.app)
//   APNS_HOST      default api.push.apple.com (TestFlight + App Store); api.sandbox.push.apple.com for Xcode builds
// Google (FCM HTTP v1), for the Android app: the service account's key signs a request for an hour-long access token.
//   FCM_KEY_FILE   path to the Firebase service account's JSON key
//   FCM_HOST       default https://fcm.googleapis.com
import crypto from "node:crypto";
import { readFileSync } from "node:fs";
import http2 from "node:http2";

const b64 = (x) => Buffer.from(typeof x === "string" ? x : JSON.stringify(x)).toString("base64url");

// push(token, msg, platform) resolves to "ok", "gone" (the token is dead: forget it) or "fail". Never rejects.
// push.sends says which platforms are set up.
export function makePusher(env = process.env) {
  const apple = makeApple(env), google = makeGoogle(env);
  if (!apple && !google) return null;
  const push = async (token, msg, platform = "ios") => (await (platform === "android" ? google : apple)?.(token, msg)) ?? "fail";
  return Object.assign(push, { sends: { ios: !!apple, android: !!google } });
}

function makeGoogle(env) {
  if (!env.FCM_KEY_FILE) return null;
  let account, key;
  // A bad key turns off Android pushes only, not the game or Apple's.
  try {
    account = JSON.parse(readFileSync(env.FCM_KEY_FILE, "utf8"));
    key = crypto.createPrivateKey(account.private_key);
  } catch (e) {
    return console.warn("fcm: no Android pushes, can't use FCM_KEY_FILE:", e.code ?? e.name), null; // the code only: a parse error quotes the file
  }
  const url = `${env.FCM_HOST || "https://fcm.googleapis.com"}/v1/projects/${account.project_id}/messages:send`;
  let access = null, accessUntil = 0; // access: a promise, so pushes sent together share one request
  const askAccess = async () => {
    const iat = Math.floor(Date.now() / 1000);
    const head = `${b64({ alg: "RS256", typ: "JWT" })}.${b64({ iss: account.client_email, scope: "https://www.googleapis.com/auth/firebase.messaging", aud: account.token_uri, iat, exp: iat + 3600 })}`;
    const assertion = `${head}.${crypto.sign("sha256", Buffer.from(head), key).toString("base64url")}`;
    const res = await fetch(account.token_uri, { method: "POST", signal: AbortSignal.timeout(10_000),
      body: new URLSearchParams({ grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer", assertion }) });
    if (!res.ok) throw new Error(`no access token: ${res.status}`);
    return (await res.json()).access_token;
  };
  const auth = () => {
    if (!access || Date.now() > accessUntil) { access = askAccess(); accessUntil = Date.now() + 50 * 60_000; }
    return access;
  };
  return async (token, { title, body, data = {} }) => {
    try {
      const bearer = await auth().catch((e) => { access = null; throw e; });
      const res = await fetch(url, { method: "POST", signal: AbortSignal.timeout(10_000),
        headers: { authorization: `Bearer ${bearer}`, "content-type": "application/json" },
        // FCM takes only strings in data.
        body: JSON.stringify({ message: { token, notification: { title, body }, android: { priority: "high" }, data: Object.fromEntries(Object.entries(data).map(([k, v]) => [k, String(v)])) } }) });
      if (res.ok) return "ok";
      if (res.status === 401) access = null;
      const out = await res.text();
      // Only UNREGISTERED means a dead token. A bare 404 can be a wrong project, which must not wipe every token.
      if (/"UNREGISTERED"/.test(out)) return "gone";
      console.warn("fcm", res.status, out);
    } catch (e) {
      console.warn("fcm", e.message);
    }
    return "fail";
  };
}

function makeApple(env) {
  const { APNS_KEY_FILE, APNS_KEY_ID, APNS_TEAM_ID } = env;
  if (!APNS_KEY_FILE || !APNS_KEY_ID || !APNS_TEAM_ID) return null;
  const key = crypto.createPrivateKey(readFileSync(APNS_KEY_FILE));
  const topic = env.APNS_TOPIC || "org.stackerbot.app";
  const host = `https://${env.APNS_HOST || "api.push.apple.com"}`;
  let jwt, jwtAt = 0, session;
  // Apple wants the token reissued between 20 and 60 minutes; 40 is safe both ways.
  const auth = () => {
    if (Date.now() - jwtAt > 40 * 60_000) {
      const head = `${b64({ alg: "ES256", kid: APNS_KEY_ID })}.${b64({ iss: APNS_TEAM_ID, iat: Math.floor(Date.now() / 1000) })}`;
      jwt = `${head}.${crypto.sign("sha256", Buffer.from(head), { key, dsaEncoding: "ieee-p1363" }).toString("base64url")}`;
      jwtAt = Date.now();
    }
    return jwt;
  };
  const connect = () => {
    if (session && !session.closed && !session.destroyed) return session;
    session = http2.connect(host);
    session.on("error", () => {}); // a dropped connection just reconnects on the next push
    session.unref();
    return session;
  };
  return (token, { title, body, data = {} }) => new Promise((resolve) => {
    try {
      const req = connect().request({ ":method": "POST", ":path": `/3/device/${token}`, authorization: `bearer ${auth()}`,
        "apns-topic": topic, "apns-push-type": "alert", "apns-priority": "10", "content-type": "application/json" });
      let out = "";
      req.setEncoding("utf8");
      req.on("response", (h) => (req.status = h[":status"]));
      req.on("data", (d) => (out += d));
      req.on("end", () => resolve(req.status === 200 ? "ok" : req.status === 410 || /BadDeviceToken|Unregistered/.test(out) ? "gone" : (console.warn("apns", req.status, out), "fail")));
      req.on("error", () => resolve("fail"));
      req.end(JSON.stringify({ aps: { alert: { title, body }, sound: "default" }, ...data }));
    } catch {
      resolve("fail");
    }
  });
}
