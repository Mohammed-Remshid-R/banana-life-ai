export async function analyzeBanana(file) {

  const formData = new FormData();

  formData.append("image", file);


  const response = await fetch(
    "/api/analyze",
    {
      method: "POST",
      body: formData
    }
  );


  if (!response.ok) {

    let message =
      "Analysis failed.";

    try {

      const data =
        await response.json();

      message =
        data.error || message;

    } catch {

      // Ignore JSON parsing error

    }

    throw new Error(message);
  }


  return response.json();
}
