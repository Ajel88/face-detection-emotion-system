import speech_recognition as sr

def test_microphone():
    recognizer = sr.Recognizer()
    print("Step 1: Creating recognizer... Done!")
    
    try:
        print("Step 2: Accessing microphone...")
        with sr.Microphone() as source:
            print("✅ Microphone accessed successfully!")
            
            print("Step 3: Adjusting for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            print("✅ Noise adjustment complete!")
            
            print("Step 4: Speak something now! (You have 5 seconds)")
            print("🎤 Speak clearly into your microphone...")
            
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
            print("✅ Audio captured! Processing...")
            
            print("Step 5: Sending to Google for recognition...")
            text = recognizer.recognize_google(audio)
            print(f"✅ You said: '{text}'")
            return text
            
    except sr.WaitTimeoutError:
        print("❌ No speech detected within 5 seconds.")
        print("💡 Try speaking louder or check your microphone connection.")
    except sr.UnknownValueError:
        print("❌ Could not understand the audio.")
        print("💡 Speak clearly and try again.")
    except sr.RequestError as e:
        print(f"❌ Network error: {e}")
        print("💡 Check your internet connection.")
    except OSError as e:
        print(f"❌ Operating System error: {e}")
        print("💡 Make sure your microphone is connected and not in use by another app.")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        print(f"💡 Error type: {type(e).__name__}")

if __name__ == "__main__":
    print("="*50)
    print("MICROPHONE TEST")
    print("="*50)
    print("This will test if your microphone is working with Python.")
    print("Please speak clearly when prompted.\n")
    
    result = test_microphone()
    
    if result:
        print("\n" + "="*50)
        print(f"✅ SUCCESS! You said: '{result}'")
        print("="*50)
    else:
        print("\n" + "="*50)
        print("❌ TEST FAILED - Check the error above.")
        print("="*50)