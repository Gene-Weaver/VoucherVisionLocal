// Step-by-step instructions shown beside each service on the Keys tab.
//   where   'web' (done on a website) or 'app' (done on this page)
//   text    one or more paragraphs; **bold** and `code` are the only markup
//   link    [label, https address] opened in the web browser
//   img     a file under /ui/img/guides/ (left out when the file is not there)
// The Google Vertex AI steps follow docs/guides/vertex_ai.md.

const SHOTS = '/ui/img/guides/';

export const KEY_GUIDES = {
    openrouter: [
        { where: 'web', title: 'Open OpenRouter', text: 'Sign in at **openrouter.ai** and add credit under **Credits**.', link: ['Open OpenRouter keys', 'https://openrouter.ai/settings/keys'] },
        { where: 'web', title: 'Create a key', text: 'Open **Keys** and click **Create key**. Copy it now; it is shown once.' },
        { where: 'app', title: 'Paste the key and save', text: 'The key starts with `sk-or-`. Paste it in the box on the left and click **Save**. The dot turns green when the key works.' },
        { where: 'app', title: 'Choose models', text: 'Open the **Models** tab, then **OpenRouter**, and add the models you want.' },
    ],
    gemini: [
        { where: 'web', title: 'Open Google AI Studio', text: 'Sign in at **aistudio.google.com/apikey** with your Google account.', link: ['Open Google AI Studio', 'https://aistudio.google.com/apikey'] },
        { where: 'web', title: 'Create an API key', text: 'Click **Create API key** and choose a Google Cloud project that has billing enabled. Without billing the key runs on the free tier, which has low limits.' },
        { where: 'app', title: 'Paste the key and save', text: 'The key starts with `AIza`. Paste it in the box on the left and click **Save**. The dot turns green when the key works.' },
        { where: 'app', title: 'Choose models', text: 'Open the **Models** tab, then **Direct**, and add the Gemini models you want.' },
    ],
    vertex: [
        { where: 'web', title: 'Create a Google Cloud project', img: 'vertex/cloud_home.jpg', link: ['Open Google Cloud Console', 'https://console.cloud.google.com'],
            text: 'Go to **console.cloud.google.com**, click the project picker at the top, and choose **New project**.\n\nGive it a name. The **Project ID** shown under the name field (for example `testing-vvgo-as-a-user`) is what this app needs later, not the display name. Note it down.' },
        { where: 'web', title: 'Link a billing account', img: 'vertex/sestup_billing.jpg',
            text: 'Open **Billing** from the left-hand menu of the new project and click **Link a billing account**.\n\nVertex AI is a paid service. Calls will not run without billing.' },
        { where: 'web', title: 'Enable the Vertex AI / Agent Platform API', img: 'vertex/vertex_disabled.jpg',
            text: 'Google recently renamed **Vertex AI** to **Agent Platform**. Search for either name in the top search bar, open it, and click **Enable APIs** on the banner at the top.' },
        { where: 'web', title: 'Check that your Google account can use the project', img: 'vertex/assign_role_to_service_account.jpg',
            text: '**If you created the project yourself, skip this step.** You are its Owner.\n\nIf someone else owns the project, ask them to give your Google account the **Vertex AI User** role (shown as **Agent Platform User**) and the **Service Usage Consumer** role, in **IAM & admin > IAM > Grant access**.' },
        { where: 'app', title: 'Enter your project ID', img: 'vertex/local_keys_card.jpg',
            text: 'Type the **Project ID** from step 1 in the box on the left and click **Save**.' },
        { where: 'app', title: 'Install the Google sign-in tool', img: 'vertex/local_install_tool.jpg',
            text: 'Under **Method 1: Sign in with Google** on the left, click **Install**.\n\nGoogle only signs people in through its own tool. The app downloads a copy for itself and keeps it in its own folder. Nothing is installed system-wide, and you do not need a terminal.' },
        { where: 'app', title: 'Sign in with Google', img: 'vertex/local_ready_to_sign_in.jpg',
            text: 'Click **Sign in with Google**. Your web browser opens Google\'s sign-in page.\n\nChoose the Google account that can use the project. Google asks whether **Google Auth Library** may access your account (that is the name of its sign-in tool): click **Continue**, then **Allow**. When the browser says you are authenticated, come back here.' },
        { where: 'app', title: 'Test, then choose models', img: 'vertex/local_signed_in_tested.jpg',
            text: 'Click **Test**. **"Signed in. Calls will be billed to this project."** means everything is connected, and the dot turns green.\n\nThen open the **Models** tab, then **Direct**, and add the Gemini models you want from the Google Vertex AI card.' },
    ],
    anthropic: [
        { where: 'web', title: 'Open the Anthropic Console', text: 'Sign in at **console.anthropic.com**.\n\nA Claude.ai subscription is not the same thing: the Console is separate and needs its own credit.', link: ['Open Anthropic Console', 'https://console.anthropic.com/settings/keys'] },
        { where: 'web', title: 'Add credit', text: 'Open **Billing** and buy credit. A key with no credit is refused.' },
        { where: 'web', title: 'Create a key', text: 'Open **API keys** and click **Create key**. Copy it now; it is shown once.' },
        { where: 'app', title: 'Paste the key and save', text: 'The key starts with `sk-ant-`. Paste it in the box on the left and click **Save**. The dot turns green when the key works.' },
        { where: 'app', title: 'Choose models', text: 'Open the **Models** tab, then **Direct**, and add the Claude models you want.' },
    ],
    openai: [
        { where: 'web', title: 'Open the OpenAI platform', text: 'Sign in at **platform.openai.com** and add a payment method under **Billing**.', link: ['Open OpenAI API keys', 'https://platform.openai.com/api-keys'] },
        { where: 'web', title: 'Create a key', text: 'Open **API keys** and click **Create new secret key**. An all-permissions key is simplest. Copy it now; it is shown once.' },
        { where: 'app', title: 'Paste the key and save', text: 'The key starts with `sk-`. Paste it in the box on the left and click **Save**. The dot turns green when the key works.' },
        { where: 'app', title: 'Choose models', text: 'Open the **Models** tab, then **Direct**, and add the GPT models you want.' },
    ],
    huggingface: [
        { where: 'web', title: 'Create an access token', text: 'At **huggingface.co/settings/tokens**, create a token with **Read** access.', link: ['Open Hugging Face tokens', 'https://huggingface.co/settings/tokens'] },
        { where: 'web', title: 'Accept the model\'s license', text: 'Open the gated model\'s page on huggingface.co and accept its terms. Most models in this app are not gated and need no token.' },
        { where: 'app', title: 'Paste the token and save', text: 'The token starts with `hf_`. Paste it in the box on the left and click **Save**.' },
    ],
};

export function guideImage(name) {
    return name ? SHOTS + name : null;
}
