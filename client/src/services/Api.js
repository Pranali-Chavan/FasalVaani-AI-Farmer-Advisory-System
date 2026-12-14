
const API_URL = process.env.EXPO_PUBLIC_API_URL;

export async function askAgriGPT(question) {
  if (!API_URL) {
    throw new Error("Backend API URL is not configured.");
  }

  try {
    const response = await fetch(`${API_URL}/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({ query: question }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(
        `Backend returned ${response.status}: ${errorText}`
      );
    }

    const data = await response.json();
    const answer = data.response ?? data.answer;

    if (!answer) {
      throw new Error("No answer was returned by the backend.");
    }

    return answer;
  } catch (error) {
    console.error("AgriGPT API Error:", error);
    throw error;
  }
}
