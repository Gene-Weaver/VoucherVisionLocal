# Bill Gemini calls to your own Google Cloud project (Vertex AI)

This guide sets up your own Google Cloud project so that VoucherVisionLocal runs
Gemini through **Vertex AI**, billed to **your** Google Cloud billing account.
You sign in with your Google account from inside the app. There is no key to
copy and nothing to install by hand.

The same steps are shown inside the app: open the **Keys** tab and choose
**Google Vertex AI**.

Use this path if:

- Google AI Studio API keys aren't available in your region.
- Your organization (university, employer, etc.) requires that AI costs land on
  an institutional Google Cloud account.
- Your organization only allows you to use Enterprise-grade services.
- You'd rather not use a long-lived AI Studio key.

If none of these apply, a Google AI Studio key (**Google Gemini** on the Keys
tab) is simpler.

**How this differs from VoucherVisionGO.** On the VoucherVisionGO server you grant
*our* service account access to your project and link the project to your
VoucherVisionGO account. VoucherVisionLocal runs on your own computer, so there is
no server in between and nothing to link: you sign in to Google as yourself, and
the calls go straight from your computer to your project. Steps 1 to 3 below are
the same as the VoucherVisionGO guide.

The sign-in stays on this computer, in the app's own data folder. It is never sent
to VoucherVision or anyone else.

---

## Prerequisites

- A Google account that can create Google Cloud projects.
- A credit card or institutional billing account you can attach to the project.
  Vertex AI is a paid API. Calls will not run without billing enabled.

---

## Step 1: Create a new Google Cloud project

Go to [console.cloud.google.com](https://console.cloud.google.com), click the
project picker at the top, and choose **New project**.

![Open the project picker and click New project](vertex/cloud_home.jpg)

Give the project a name. If your Google account is managed by an institution
(university, employer), you may see additional "Parent resource" / organization
options below the name field. Pick the appropriate organization, or leave it as
"No organization" for a personal project.

![Name your new project](vertex/create_new_project.jpg)

Once the project is created, switch to it using the project picker at the top of
the console.

**Important:** the **Project ID** (the slug shown under the name field when
creating the project, e.g. `testing-vvgo-as-a-user`) is what you give to
VoucherVisionLocal later, *not* the display name. Note it down.

![New project selected; billing must be set up on this account or organization](vertex/create_new_project_2.jpg)

---

## Step 2: Link a billing account

Open **Billing** from the left-hand navigation (or search for "Billing" in the
top search bar). If the project doesn't have a billing account yet, you'll see
"This project has no billing account."

Click **Link a billing account**. If you've never used Google Cloud billing
before, you'll be taken through a one-time billing-account setup flow first.

![Link a billing account to the new project](vertex/sestup_billing.jpg)

---

## Step 3: Enable the Vertex AI / Agent Platform API

Google recently rebranded **Vertex AI** to **Agent Platform**. The underlying API
is the same.

Search for "Agent Platform" (or "Vertex AI") in the top search bar and open the
product page. You'll see a banner at the top of the overview page: **Enable APIs
to access full platform capabilities**. Click **Enable APIs**.

![Enable the Vertex AI / Agent Platform API](vertex/vertex_disabled.jpg)

---

## Step 4: Check that your Google account can use the project

**If you created the project yourself in Step 1, skip this step.** You are its
Owner, which already includes everything needed.

If someone else owns the project (for example your institution's IT office), ask
them to give *your Google account* these two roles on it:

- **Vertex AI User** (in the console it now appears as **Agent Platform User**;
  the same underlying `roles/aiplatform.user`)
- **Service Usage Consumer** (`roles/serviceusage.serviceUsageConsumer`)

They do this in **IAM & admin > IAM > + Grant access**, pasting your Google
account's email address as the new principal.

![Search for IAM & admin](vertex/iAM_and_admin.jpg)

![Search "vertex ai user" and pick Agent Platform User](vertex/assign_role_to_service_account.jpg)

---

## Step 5: Enter your project ID in VoucherVisionLocal

Open VoucherVisionLocal, go to the **Keys** tab, and choose **Google Vertex AI**
in the list on the left.

![Google Vertex AI on the Keys tab](vertex/local_keys_card.jpg)

In **Google Cloud project ID**, type the **Project ID** from Step 1 (for example
`testing-vvgo-as-a-user`, *not* the display name), and click **Save**.

---

## Step 6: Install the Google sign-in tool (once)

The form shows two methods of signing in. This guide uses **Method 1: Sign in with Google**.

Google only signs people in through its own tool,
the Google Cloud CLI. Click **Install**. The app downloads its own copy (about 50
to 100 MB), checks it, and keeps it in the app's data folder. Nothing is installed
system-wide, and you do not need to open a terminal.

![Installing the Google sign-in tool](vertex/local_install_tool.jpg)

If the Google Cloud CLI is already on your computer, the app uses it and this
step shows as done.

---

## Step 7: Sign in with Google

Click **Sign in with Google**. Your web browser opens Google's sign-in page.

![Sign in with Google is ready](vertex/local_ready_to_sign_in.jpg)

1. Choose the Google account that owns (or was given access to) the project.

   ![Choose your Google account](vertex/local_browser_choose_account.jpg)

2. Google asks whether **Google Auth Library** may access your Google Account.
   That is the name Google gives its sign-in tool. Click **Continue**, then
   **Allow**.

   ![Allow access](vertex/local_browser_allow.jpg)

3. The browser shows a page saying you are now authenticated. You can close it.

   ![Signed in](vertex/local_browser_done.jpg)

Back in VoucherVisionLocal, Method 1 now says **Signed in as** followed by your
email address.

If the browser did not open, click **Open the sign-in page again** in the app.

---

## Step 8: Test, then choose models

Click **Test**. **"Signed in. Calls will be billed to this project."** means
everything is connected, and the dot beside Google Vertex AI turns green.

![Signed in, and the test passed](vertex/local_signed_in_tested.jpg)

If the test reports a problem, it says which one: see Troubleshooting below.

Then open the **Models** tab, then **Direct**. The **Google Vertex AI** card
lists the Gemini models your project can use. Click **+ Add** on the ones you
want; they then appear in the OCR and Parsing lists on the VVL tab.

![Google Vertex AI on the Direct tab](vertex/local_direct_tab.jpg)

The app always uses the `global` Vertex AI location, which serves the whole
Gemini family.

---

## Verify billing lands on your project

In the Google Cloud Console for your project, open **Billing > Reports** (or
**Billing > Cost table**). After a successful run you should see Vertex AI line
items under your project.

---

## Sign out or revoke access later

Either one of these is enough on its own.

**Option A: sign out in the app.** On the Keys tab, click **Sign out** under
Method 1. The app forgets the sign-in and asks Google to end it.

**Option B: remove the access in your Google Account.** Open
[myaccount.google.com/permissions](https://myaccount.google.com/permissions),
find **Google Auth Library**, and remove its access. Google then refuses any call
made with the old sign-in. This also signs out any other program on your
computers that uses the Google Cloud CLI's sign-in.

---

## Troubleshooting

### The browser never opened

Click **Open the sign-in page again** under Method 1. If you closed the
browser page without finishing, click **Cancel** and then **Sign in with Google**
again.

### "The sign-in did not finish"

You closed the page, clicked Cancel on Google's page, or waited more than ten
minutes. Click **Sign in with Google** again.

### "The Google sign-in has ended. Sign in again on the Keys tab."

Google ends a sign-in after a while (how long depends on your organization's
rules), or when you change your password. Sign in again.

### "The Vertex AI API is not enabled on the Google Cloud project"

Repeat Step 3 on the project whose ID you saved.

### "Billing is not enabled on the Google Cloud project"

Repeat Step 2 on the project whose ID you saved.

### "Google refused the call ... Check the project ID, and that the signed-in account has the Vertex AI User role"

- The Project ID you saved must be exactly the Project ID from Step 1.
- You must be signed in with the Google account that owns the project or was
  given the two roles in Step 4.
- A role change can take a minute or two to take effect.

### Your organization blocks the sign-in

Some institutions do not allow the Google Cloud CLI to sign in. Google's page
then says the app is blocked. Ask your administrator, or use a service account
key instead (**Method 2: Service account key** on the same form).

### A model is missing or answers "not found"

Preview models are not offered to every project. Open **Model Garden** in your
project to see which Gemini models it can use.
